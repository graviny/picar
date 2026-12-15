"""Floor calibration. Run once (camera is fixed):  python calib.py
Floor frame = depth-fitted floor plane, origin at origin tag center, +x toward x_axis tag,
+z up (toward camera). Metric scale comes from depth, not from tape measurements.
Saves camera pose (R, t: X_cam = R @ X_floor + t) and pixel->floor homography to calib.npz."""
import sys
import cv2
import numpy as np
import yaml


class Calib:
    def __init__(self, K, dist, R, t, H, floor_h):
        self.K, self.dist, self.R, self.t, self.H = K, dist, R, t.reshape(3), H
        self.floor_h = floor_h          # per-pixel floor height bias (depth subsampled by map.stride)
        self.C = -R.T @ self.t                      # camera center in floor frame
        self.rvec = cv2.Rodrigues(R)[0]

    def pix2floor(self, px):
        return cv2.perspectiveTransform(np.asarray(px, np.float64).reshape(-1, 1, 2), self.H).reshape(-1, 2)

    def floor2pix(self, xy, z=0.0):
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        P = np.column_stack([xy, np.full(len(xy), z)])
        return cv2.projectPoints(P, self.rvec, self.t, self.K, self.dist)[0].reshape(-1, 2)

    def pix_at_height(self, px, h):
        """Intersect pixel rays with plane z=h (parallax-correct floor xy of a raised point)."""
        u = cv2.undistortPoints(np.asarray(px, np.float64).reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        D = np.column_stack([u, np.ones(len(u))]) @ self.R      # rays in floor frame
        s = (h - self.C[2]) / D[:, 2]
        return (self.C + s[:, None] * D)[:, :2]


def load(path):
    z = np.load(path)
    return Calib(*(z[k] for k in ('K', 'dist', 'R', 't', 'H', 'floor_h')))


def fit_plane(P, iters=4, tol=0.02):
    keep = np.ones(len(P), bool)
    for _ in range(iters):
        c = P[keep].mean(0)
        n = np.linalg.svd(P[keep] - c, full_matrices=False)[2][2]
        d = -n @ c
        if d < 0:                                    # orient so camera side is +height
            n, d = -n, -d
        r = P @ n + d
        keep = np.abs(r) < tol
    return n, d, np.abs(r[keep]).mean(), keep.mean()


def run(cfg, n_frames=20):
    from camera import Camera
    ft = cfg['floor_tags']
    cam = Camera(cfg['camera'])
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ft['dict'])))
    seen, depths = {}, []
    try:
        for _ in range(10):
            cam.read()
        for _ in range(n_frames):
            color, depth, _ = cam.read()
            depths.append(depth)
            co, ids, _ = det.detectMarkers(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
            for c, i in zip(co, [] if ids is None else ids.ravel()):
                seen.setdefault(int(i), []).append(c[0].mean(0))
    finally:
        cam.stop()
    px = {k: np.mean(v, 0) for k, v in seen.items() if len(v) >= n_frames // 2 and k in ft['ids']}
    if ft['origin_id'] not in px or ft['x_axis_id'] not in px or len(px) < 4:
        sys.exit(f'floor tags not detected reliably, got {sorted(px)}')

    # floor plane from depth, inside the tag quad (mostly bare floor)
    D = np.median(np.array(depths), 0)
    mask = np.zeros(D.shape, np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.array(list(px.values()), np.int32)), 1)
    v, u = np.nonzero(mask & (D > 0))
    z = D[v, u]
    P = np.column_stack([(u - cam.K[0, 2]) / cam.K[0, 0] * z, (v - cam.K[1, 2]) / cam.K[1, 1] * z, z])
    n, d, resid, inl = fit_plane(P)

    # tag centers in camera frame = pixel rays hitting the plane
    def on_plane(p):
        r = np.append(cv2.undistortPoints(p.reshape(1, 1, 2), cam.K, cam.dist).ravel(), 1)
        return r * (-d / (n @ r))
    O, Xp = on_plane(px[ft['origin_id']]), on_plane(px[ft['x_axis_id']])
    ex = (Xp - O) / np.linalg.norm(Xp - O)
    ez = n                                           # points toward camera
    ey = np.cross(ez, ex)
    R = np.column_stack([ex, ey, ez])                # floor -> camera
    t = O
    floor = {k: R.T @ (on_plane(p) - t) for k, p in px.items()}
    ids = sorted(px)
    H = cv2.findHomography(np.array([px[k] for k in ids]), np.array([floor[k][:2] for k in ids]))[0]

    # depth on a flat floor still bends by several cm toward the image edges: store that bias per
    # pixel. Only floor-like pixels (< 6 cm) count, so things present now are still obstacles later.
    s = cfg['map']['stride']
    zs = D[::s, ::s]
    v, u = np.mgrid[0:D.shape[0]:s, 0:D.shape[1]:s]
    Pc = np.stack([(u - cam.K[0, 2]) / cam.K[0, 0] * zs, (v - cam.K[1, 2]) / cam.K[1, 1] * zs, zs], -1)
    floor_h = ((Pc - t) @ R)[..., 2]
    floor_h[(zs <= 0) | (np.abs(floor_h) > 0.06)] = 0
    floor_h = floor_h.astype(np.float32)

    np.savez(cfg['calib_file'], K=cam.K, dist=cam.dist, R=R, t=t, H=H, floor_h=floor_h)
    cal = load(cfg['calib_file'])
    print(f'depth plane: residual {resid * 1000:.1f} mm, inliers {inl:.0%}')
    print(f'camera center (floor frame) {cal.C.round(3)}  <- z = camera height')
    print('floor tag centers (m):', {k: floor[k][:2].round(3).tolist() for k in ids})
    print(f'floor height bias (cm) p5/p50/p95: {np.percentile(floor_h[floor_h != 0], [5, 50, 95]).round(3) * 100}')
    print(f'saved {cfg["calib_file"]}')


def preview(cfg):
    """Live view for placing the floor tags: detected ones get a green box, missing ids are listed. q quits."""
    from camera import Camera
    ft = cfg['floor_tags']
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ft['dict'])))
    cam = Camera(cfg['camera'])
    try:
        while True:
            img = cam.read()[0]
            co, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            seen = set()
            for c, i in zip(co, [] if ids is None else ids.ravel()):
                if int(i) in ft['ids']:
                    seen.add(int(i))
                    cv2.polylines(img, [c[0].astype(np.int32)], True, (0, 255, 0), 3)
                    cv2.putText(img, str(int(i)), tuple(c[0].mean(0).astype(int) + (25, 0)),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3, cv2.LINE_AA)
            missing = [i for i in ft['ids'] if i not in seen]
            msg = 'all floor tags OK - press q, then run: python calib.py' if not missing else f'MISSING floor tags: {missing}'
            cv2.rectangle(img, (0, 0), (img.shape[1], 40), (0, 0, 0), -1)
            cv2.putText(img, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0) if not missing else (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imshow('floor tags', img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    conf = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    preview(conf) if '--preview' in sys.argv else run(conf)
