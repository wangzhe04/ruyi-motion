"""Optional nearest eight trunk samples. Device chooses indices, CPU evaluates the original distances and contact."""
from contextlib import contextmanager

import numpy as np

import motion_surface as skin

PARTS = tuple((side, part) for side in ("left", "right") for part in ("hand", "forearm"))


def _unpack(rows, n):
    if type(rows) is not dict or rows.keys() != {"samples", "ties"}:
        return None
    if type(rows["ties"]) is not int or not 0 <= rows["ties"] <= n*1024:
        return None
    data = rows["samples"]
    if type(data) is not list or len(data) != 4*n*4 or any(type(v) is not float for v in data):
        return None
    result = np.array(data, dtype=np.float64).reshape(4, n, 4)
    if (not np.isfinite(result).all() or np.any(result[:, :, 0] < 0)
            or np.max(result[:, :, 0]) > 10. or np.max(np.abs(result[:, :, 1:])) > 1005.):
        return None
    return result


@contextmanager
def routing(send):
    """Only the measured, standard body in this sequential CPU job gets the optional callback."""
    import motion_selfclip as clip

    def request(turned, xyz, busy):
        if (not 48 <= len(busy) <= len(xyz) <= 512 or skin.NEAR != 8
                or skin.motion_rules.rule() != skin.motion_rules.NOW or skin.motion_rules.NOW < 57
                or type(turned) is not np.ndarray or type(xyz) is not np.ndarray
                or turned.shape != (len(xyz), 77, 3, 3) or xyz.shape != (len(xyz), 77, 3)
                or turned.dtype not in (np.float32, np.float64) or xyz.dtype != turned.dtype):
            return None
        # Keep the caller's original dtype for near_trunk(). Projection of these patches is double precision.
        try:
            body = dict(turned=np.ascontiguousarray(turned[busy], dtype=float), xyz=np.ascontiguousarray(xyz[busy], dtype=float))
            if not clip.valid_job(body):
                return None
            values = send(body)
            if values is None:
                return None
            result = {}
            for key, part in zip(PARTS, values):
                depth, where = np.zeros(len(xyz)), np.zeros((len(xyz), 3))
                depth[busy], where[busy] = part[:, 0], part[:, 1:]
                result[key] = depth, where
            return result
        except (InterruptedError, TimeoutError):
            raise
        except Exception:
            return None

    token = skin._PRESSURE.set(request)
    try:
        yield
    finally:
        skin._PRESSURE.reset(token)


def measure(job, nearest):
    """Only accepted busy frames. Return the compact original report, never device buffers or neighbour lists."""
    import motion_selfclip as clip
    if (not clip.valid_job(job) or len(job["turned"]) < 48 or skin.NEAR != 8
            or skin.motion_rules.rule() != skin.motion_rules.NOW or skin.motion_rules.NOW < 57):
        return None
    turned, xyz, rig = job["turned"], job["xyz"], skin.skin()
    patches = [p for side in ("left", "right") for p in rig[side]]
    body, count = rig["body"], sum(p.count for p in patches)
    if not 9 <= body.count <= 4096 or not 1 <= count <= 1024 or len(patches) != 4:
        return None
    points = [p.points_at(turned, xyz) for p in patches]
    gap, ties = np.empty((len(xyz), count)), 0
    for start in range(0, len(xyz), 128):
        stop = min(start+128, len(xyz))
        posed = np.ascontiguousarray(body.points_at(turned[start:stop], xyz[start:stop]))
        ways = np.ascontiguousarray(body.normals_at(turned[start:stop]))
        query = np.ascontiguousarray(np.concatenate([p[start:stop] for p in points], axis=1))
        # An unusual rig or an unavailable GPU must take the complete original path.
        if not all(a.dtype == np.float64 and np.isfinite(a).all() for a in (posed, ways, query)):
            return None
        ids = nearest(posed, query)
        if (type(ids) is not np.ndarray or ids.shape != (*query.shape[:2], 8) or ids.dtype != np.int32
                or np.any(ids < -1) or np.any(ids >= body.count)):
            return None
        for k, frame in enumerate(posed):
            selected = ids[k].astype(np.intp)
            tie = np.flatnonzero((selected < 0).any(axis=1))
            if len(tie):
                from scipy.spatial import cKDTree
                ties += len(tie)
                selected[tie] = cKDTree(frame, balanced_tree=False).query(query[k, tie], k=8)[1]
            delta = query[k, :, None]-frame[selected]
            square = delta*delta
            away = np.sqrt((square[:, :, 0]+square[:, :, 1])+square[:, :, 2])
            strict = away[:, 1:] > away[:, :-1]
            if len(tie):
                strict[tie] = True
            if not strict.all():
                return None
            gap[k+start] = skin._signed(query[k], frame, ways[k], rig["trunk"], away, selected)[0]
    first, samples = 0, []
    for patch in points:
        last = first+patch.shape[1]
        least, share = skin._weights(gap[:, first:last])
        samples.append(np.column_stack((np.maximum(0., -least), np.sum(share[..., None]*patch, axis=1))))
        first = last
    return dict(samples=np.asarray(samples).ravel().tolist(), ties=ties)


def launch(torch, module, body, points):
    frames, n, _ = body.shape
    q = points.shape[1]
    a = torch.from_numpy(body).to("cuda")
    b = torch.from_numpy(points).to("cuda")
    ids = torch.empty((frames, q, 8), dtype=torch.int32, device="cuda")
    module("closest_eight", ((q+127)//128, frames), a, b, n, q, ids)
    return ids.cpu().numpy()


KERNEL = r"""
// Exact candidate ordering. The ninth neighbour allows a CPU recheck of ties at the cutoff.
extern "C" __global__ void closest_eight(const double* body, const double* asked, int n, int q, int* result){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=q)return;
    int f=blockIdx.y;
    const double* p=asked+3*(f*q+i);
    const double px=p[0],py=p[1],pz=p[2];
    const double* frame=body+3*f*n;
    double ds[9];
    int ids[9];
    #pragma unroll
    for(int k=0;k<9;k++){ds[k]=1.e200;ids[k]=-1;}
    #pragma unroll 1
    for(int t=0;t<n;t++){
        const double* b=frame+3*t;
        double x=__dsub_rn(px,b[0]);
        double y=__dsub_rn(py,b[1]);
        double z=__dsub_rn(pz,b[2]);
        double d=__dadd_rn(__dadd_rn(__dmul_rn(x,x),__dmul_rn(y,y)),__dmul_rn(z,z));
        if(d<ds[8]){
            int id=t;
            #pragma unroll
            for(int k=0;k<9;k++){
                bool swap=d<ds[k];
                double a=ds[k];
                int b=ids[k];
                ds[k]=swap?d:a;
                ids[k]=swap?id:b;
                d=swap?a:d;
                id=swap?b:id;
            }
        }
    }
    bool tie=false;
    #pragma unroll
    for(int k=0;k<8;k++){
        tie |= (ds[k+1]-ds[k])<=1.e-12*(1.+ds[k+1]);
    }
    #pragma unroll
    for(int k=0;k<8;k++){
        result[(f*q+i)*8+k]=tie?-1:ids[k];
    }
}
"""
