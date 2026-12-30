"""Optional worker for whole-take body overlap checks. Importing this module does not start CUDA.

A dedicated process may keep one Service alive, send a list of jobs and return each JSON response
to the matching client. None asks the client to do its ordinary CPU check. The scheduler owns
admission and queue timing. Bind data are private to the device worker.
"""
import ctypes
import json
import os
from pathlib import Path
from threading import RLock

import numpy as np

import motion_selfclip as sc
import motion_skin

MAX_JOBS, MAX_FRAMES = 8, 1744
_MIB = 1024*1024


class Service:
    """A single context, loaded on demand. memory_mib, if given, limits PyTorch's allocator in this process."""

    def __init__(self, *, memory_mib=None):
        self.error = None
        self._worker = None
        self._closed = False
        self._lock = RLock()
        self._memory_mib = memory_mib

    def warm(self):
        """Optionally prepare the device before serving the first batch."""
        with self._lock:
            if self._closed or self.error:
                return False
            if self._worker is None:
                try:
                    self._worker = _Worker(self._memory_mib)
                except Exception as exc:
                    self._failed(exc)
                    return False
            return True

    def compute(self, jobs):
        """Inputs and results line up by index. Anything outside the supported work goes back to the CPU."""
        with self._lock:
            output = [None]*len(jobs)
            batch, indices, frames = [], [], 0
            for i, job in enumerate(jobs):
                if len(batch) == MAX_JOBS:
                    break
                if not sc.valid_job(job) or frames+len(job["turned"]) > MAX_FRAMES:
                    continue
                batch.append((job["turned"], job["xyz"]))
                indices.append(i)
                frames += len(job["turned"])
            if not batch or not self.warm():
                return output
            try:
                results = self._worker.compute(batch)
                if len(results) != len(batch):
                    raise ValueError("Wrong number of self-intersection reports")
                for i, rows in zip(indices, results):
                    plain = json.loads(json.dumps(rows, allow_nan=False))
                    if not sc.valid_rows(plain, len(jobs[i]["turned"])):
                        raise ValueError("Invalid self-intersection report")
                    output[i] = plain
            except Exception as exc:
                self._failed(exc)
                return [None]*len(jobs)
            return output

    def pressure(self, job, reserve):
        """A separate optional task. Release the GPU ticket before evaluating distances on the CPU."""
        with self._lock:
            if not sc.valid_job(job) or not self.warm():
                return None
            worker = self._worker
            def nearest(body, points):
                def compute():
                    try:
                        return worker.nearest(body, points)
                    except Exception as exc:
                        self._failed(exc)
                        return None
                return reserve(compute)
            try:
                import motion_surface_near as near
                return near.measure(job, nearest)
            except Exception:
                return None

    def _failed(self, exc):
        # A failed kernel may poison its context. Keep this instance out of the queue.
        self.error = f"{type(exc).__name__}: {exc}"
        self.close()

    def close(self):
        with self._lock:
            worker, self._worker, self._closed = self._worker, None, True
            if worker is not None:
                try:
                    worker.close()
                except Exception as exc:
                    self.error = self.error or f"{type(exc).__name__}: {exc}"


class _Worker:
    def __init__(self, memory_mib):
        if os.name != "nt":
            raise RuntimeError("The bundled CUDA worker is available on Windows")
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        self.torch, self.index = torch, torch.cuda.current_device()
        if memory_mib is not None:
            total = torch.cuda.get_device_properties(self.index).total_memory
            torch.cuda.set_per_process_memory_fraction(memory_mib*_MIB/total, self.index)
        self.links, self.owners = {}, {}
        with torch.cuda.device(self.index), torch.inference_mode():
            self.work = torch.empty(32*_MIB//8, dtype=torch.float64, device="cuda")
            for pair in sc.DIRECTIONS:
                mine, _ = sc._spots(*pair)
                body, own = sc.shell(pair[1])
                if body.count < 6:
                    raise ValueError("A skin shell needs at least six points")
                if body not in self.owners:
                    self.owners[body] = torch.from_numpy(own.astype(np.uint8)).to("cuda")
                for part in (mine, body):
                    if part not in self.links:
                        self.links[part] = torch.from_numpy(_binding(part)).to("cuda")
            self.device = _Module(torch)
            self.near = None

    def nearest(self, body, points):
        import motion_surface_near as near
        with self.torch.cuda.device(self.index), self.torch.inference_mode():
            if self.near is None:
                self.near = _Module(self.torch, source=near.KERNEL, names=("closest_eight",))
            self.near.stream = ctypes.c_void_p(self.torch.cuda.current_stream().cuda_stream)
            return near.launch(self.torch, self.near, body, points)

    def close(self):
        with self.torch.cuda.device(self.index):
            try:
                self.device.close()
            finally:
                if self.near is not None:
                    self.near.close()

    def compute(self, batch):
        with self.torch.cuda.device(self.index), self.torch.inference_mode():
            self.device.stream = ctypes.c_void_p(self.torch.cuda.current_stream().cuda_stream)
            return self._reports(batch)

    def _reports(self, batch):
        names = list(motion_skin.body()["names"])
        offsets = np.cumsum([0]+[len(t) for t, _ in batch])
        packed = np.empty((offsets[-1], 77, 3, 4))
        lines = []
        for i, (turned, xyz) in enumerate(batch):
            clip = packed[offsets[i]:offsets[i+1]]
            clip[..., :3], clip[..., 3] = turned, xyz
            lines.append({part: sc._lines(names, xyz, part) for part in {p for pair in sc.DIRECTIONS for p in pair}})
        rig = self.torch.from_numpy(packed).to("cuda")
        results = [{} for _ in batch]
        for pair in sc.DIRECTIONS:
            a, b = pair
            tables = [{} for _ in batch]
            probes = [sc._moments(pair, bones[a], bones[b], table) for bones, table in zip(lines, tables)]
            # A single upload and download for all requests about this pair at the same round.
            while True:
                chunks, pending = [], []
                finished = True
                for i, probe in enumerate(probes):
                    moments = next(probe, None)
                    if moments is not None:
                        finished = False
                    if moments:
                        times = np.asarray(moments, float)
                        times[:, 0] += offsets[i]
                        chunks.append(times)
                        pending.append((tables[i], moments))
                if finished:
                    break
                if chunks:
                    values = self._solve(rig, pair, np.concatenate(chunks))
                    k = 0
                    for table, moments in pending:
                        table.update(zip(moments, values[k:k+len(moments)]))
                        k += len(moments)
            _, owner = sc._spots(*pair)
            for table, result in zip(tables, results):
                if not table:
                    continue
                moments = sorted(table)
                values = np.stack([table[m] for m in moments])
                indices = values[:, 1].astype(int)
                if np.any(indices < 0) or np.any(indices >= len(owner)):
                    raise ValueError("Bad skin point index")
                result[pair] = moments, values[:, 0], values[:, 2:5], values[:, 5:], owner[indices]
        return [sc._summary(xyz, rows.get) for (_, xyz), rows in zip(batch, results)]

    def _solve(self, rig, pair, moments):
        mine, _ = sc._spots(*pair)
        body, _ = sc.shell(pair[1])
        m, n = mine.count, body.count
        columns = (m+127)//128
        # Query points, shell points and normals, one winner per block and then one per moment.
        width = 3*m+6*n+8*columns+8
        cap = len(self.work)//width
        output = []
        for lo in range(0, len(moments), cap):
            times = self.torch.from_numpy(moments[lo:lo+cap]).to("cuda")
            t = len(times)
            points, shell, partial, winners = self.work[:width*t].split((3*m*t, 6*n*t, 8*columns*t, 8*t))
            self.device("skin_stage", ((t*m+127)//128, 1), rig, times, self.links[mine], t, m, 77, 0, points)
            self.device("skin_stage", ((t*n+127)//128, 1), rig, times, self.links[body], t, n, 77, 1, shell)
            self.device("deepest", (columns, t), points, shell, self.owners[body], m, n, partial)
            self.device("reduce_rows", ((t+127)//128, 1), partial, t, columns, winners)
            output.append(winners.view(t, 8).cpu().numpy())
        answer = output[0] if len(output) == 1 else np.concatenate(output)
        if not np.isfinite(answer).all():
            raise ValueError("Nonfinite skin measurement")
        return answer


def _binding(part):
    if part.joints.shape != (part.count, 4) or np.any(part.joints < 0) or np.any(part.joints >= 77):
        raise ValueError("Unexpected skin binding")
    weights = np.empty((part.count, 4, 8))
    weights[:, :, 0] = part.joints
    weights[:, :, 1:4] = part.points*part.share[..., None]
    weights[:, :, 4:7] = part.normals*part.share[..., None]
    weights[:, :, 7] = part.share
    return weights


def _check(code, operation):
    if code:
        raise RuntimeError(f"{operation} returned {code}")


def _compile(torch, source=None):
    """Compile the embedded source in memory with the NVRTC library shipped beside torch."""
    lib = ctypes.WinDLL(str(Path(torch.__file__).parent/"lib"/"nvrtc64_120_0.dll"))
    program, size = ctypes.c_void_p(), ctypes.c_size_t()
    raw = _SOURCE if source is None else source
    _check(lib.nvrtcCreateProgram(ctypes.byref(program), raw.encode("ascii"), b"skin.cu", 0, None, None), "nvrtcCreateProgram")
    try:
        major, minor = torch.cuda.get_device_capability()
        args = (ctypes.c_char_p*2)(f"--gpu-architecture=sm_{major}{minor}".encode(), b"--std=c++14")
        if lib.nvrtcCompileProgram(program, len(args), args):
            _check(lib.nvrtcGetProgramLogSize(program, ctypes.byref(size)), "nvrtcGetProgramLogSize")
            log = ctypes.create_string_buffer(size.value)
            _check(lib.nvrtcGetProgramLog(program, log), "nvrtcGetProgramLog")
            raise RuntimeError(log.value.decode(errors="replace")[:800])
        _check(lib.nvrtcGetCUBINSize(program, ctypes.byref(size)), "nvrtcGetCUBINSize")
        binary = ctypes.create_string_buffer(size.value)
        _check(lib.nvrtcGetCUBIN(program, binary), "nvrtcGetCUBIN")
        return binary
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(program))


class _Module:
    def __init__(self, torch, *, source=None, names=("skin_stage", "deepest", "reduce_rows")):
        self.driver = ctypes.WinDLL("nvcuda.dll")
        self.handle, self.calls = ctypes.c_void_p(), {}
        binary = _compile(torch) if source is None else _compile(torch, source)
        _check(self.driver.cuModuleLoadData(ctypes.byref(self.handle), binary), "cuModuleLoadData")
        try:
            for name in names:
                fun = ctypes.c_void_p()
                _check(self.driver.cuModuleGetFunction(ctypes.byref(fun), self.handle, name.encode()), name)
                self.calls[name] = fun
        except Exception:
            self.close()
            raise

    def __call__(self, name, grid, *inputs):
        values = [ctypes.c_int(v) if isinstance(v, int) else ctypes.c_void_p(v.data_ptr()) for v in inputs]
        args = (ctypes.c_void_p*len(inputs))(*(ctypes.addressof(v) for v in values))
        _check(self.driver.cuLaunchKernel(self.calls[name], grid[0], grid[1], 1, 128, 1, 1, 0, self.stream, args, None), name)

    def close(self):
        _check(self.driver.cuModuleUnload(self.handle), "cuModuleUnload")


_SOURCE = r"""
// Template-free NVRTC kernels. All geometry is double precision in reference metres.
// Transform elements are [frame, joint, 3, 4]. Each vertex stores four preweighted offsets and normals.
extern "C" __global__ void skin_stage(const double* rig, const double* times, const double* bind,
                                       int frames,int vertices,int joints,int normals,double* out) {
    int v=blockIdx.x*blockDim.x+threadIdx.x;
    if (v>=frames*vertices) return;
    int row=v/vertices, i=v%vertices;
    int f=(int)times[2*row];
    double u=times[2*row+1];
    double result[6]={0.,0.,0.,0.,0.,0.};
    for (int part=0;part<(u>0.?2:1);++part) {
        double p[6]={0.,0.,0.,0.,0.,0.};
        #pragma unroll
        for (int k=0;k<4;++k) {
            const double *w=bind+32*i+8*k;
            if(w[7]==0.)continue;
            const double *b=rig+12*((f+part)*joints+(int)w[0]);
            #pragma unroll
            for (int d=0;d<3;++d) {
                const double *t=b+4*d;
                p[d]+=w[1]*t[0]+w[2]*t[1]+w[3]*t[2]+w[7]*t[3];
                if(normals)p[d+3]+=w[4]*t[0]+w[5]*t[1]+w[6]*t[2];
            }
        }
        double mix=part?u:(1.-u);
        double mag=normals?sqrt(p[3]*p[3]+p[4]*p[4]+p[5]*p[5]):1.;
        #pragma unroll
        for (int d=0;d<3;++d) {
            result[d]+=mix*p[d];
            if(normals)result[d+3]+=mix*(p[d+3]/mag);
        }
    }
    int columns=normals?6:3;
    for (int d=0;d<columns;++d) out[v*columns+d]=result[d];
}

// Test 128 skin spots against the same shell and write one winner per block.
extern "C" __global__ void deepest(const double* query,const double* shell,const unsigned char* own,
                                   int m,int n,double* partial) {
    int lane=threadIdx.x, row=blockIdx.y, i=128*blockIdx.x+lane;
    const double *p=query+3*(row*m+i), *body=shell+6*row*n;
    double best=-1.e100, nx=0.,ny=0.,nz=0.;
    if (i<m) {
        double px=p[0],py=p[1],pz=p[2];
        double d[6]; int id[6];
        #pragma unroll
        for(int k=0;k<6;++k){ d[k]=1.e100;id[k]=-1; }
        for(int j=0;j<n;++j){
            const double *q=body+6*j;
            double x=px-q[0],y=py-q[1],z=pz-q[2];
            double dist=x*x+y*y+z*z;
            if (dist>=d[5])continue;
            int candidate=j;
            #pragma unroll
            for(int k=0;k<6;++k){
                if(dist<d[k]){
                    double prev=d[k]; int old=id[k];
                    d[k]=dist; id[k]=candidate;
                    dist=prev; candidate=old;
                }
            }
        }
        const double *q=body+6*id[0];
        double first=sqrt(d[0]);
        best=-fmax(first-.012,1.e-6);
        nx=q[3];ny=q[4];nz=q[5];
        if(first<.2 && (px-q[0])*nx+(py-q[1])*ny+(pz-q[2])*nz <.008) {
            double total=0.,flat=0.,mine=0.;
            nx=ny=nz=0.;
            #pragma unroll
            for(int k=0;k<6;++k) {
                const double *a=body+6*id[k];
                double w=exp((d[0]-d[k])/(2.*.012*.012));
                flat+=w*((px-a[0])*a[3]+(py-a[1])*a[4]+(pz-a[2])*a[5]);
                mine+=w*own[id[k]];
                nx+=w*a[3];ny+=w*a[4];nz+=w*a[5];
                total+=w;
            }
            flat/=total;
            nx/=total;ny/=total;nz/=total;
            if(flat<0. && first<fmax(.03,-1.5*flat) && mine/total>.6)best=-flat;
        }
    }
    __shared__ double depth[128];
    __shared__ int who[128];
    depth[lane]=best; who[lane]=lane;
    __syncthreads();
    #pragma unroll
    for(int bit=64;bit>0;bit/=2){
        if(lane<bit && (depth[lane]<depth[lane+bit] ||
           (depth[lane]==depth[lane+bit] && who[lane]>who[lane+bit]))){
            depth[lane]=depth[lane+bit];
            who[lane]=who[lane+bit];
        }
        __syncthreads();
    }
    if(lane==who[0]){
        double *out=partial+8*(row*gridDim.x+blockIdx.x);
        double mag=fmax(1.e-9,sqrt(nx*nx+ny*ny+nz*nz));
        out[0]=best;out[1]=(double)i;
        out[2]=p[0];out[3]=p[1];out[4]=p[2];
        out[5]=nx/mag;out[6]=ny/mag;out[7]=nz/mag;
    }
}
extern "C" __global__ void reduce_rows(const double* partial,int frames,int blocks,double* result){
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=frames)return;
    const double *best=partial+row*blocks*8;
    for (int b=1;b<blocks;++b) {
        const double *at=partial+8*(row*blocks+b);
        if(at[0]>best[0])best=at;
    }
    #pragma unroll
    for(int j=0;j<8;++j)result[8*row+j]=best[j];
}
"""
