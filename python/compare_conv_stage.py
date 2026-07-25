# 逐帧余弦对比（896 维舞台：convout / encin）
import sys, numpy as np
DIM = 896
A = np.fromfile(sys.argv[1], np.float32)
B = np.fromfile(sys.argv[2], np.float32)
print(f"[info] {sys.argv[1]} size={A.size}  {sys.argv[2]} size={B.size}")
n = min(A.size, B.size) // DIM
A = A[:n*DIM].reshape(n, DIM); B = B[:n*DIM].reshape(n, DIM)
gc = A - A.mean(); cc = B - B.mean()
print("overall cosine = %.6f" % float(np.dot(gc.ravel(), cc.ravel()) / (np.linalg.norm(gc.ravel())*np.linalg.norm(cc.ravel())+1e-12)))
cos = np.sum(A*B, 1) / (np.linalg.norm(A, axis=1)*np.linalg.norm(B, axis=1) + 1e-12)
print("per-frame mean cosine = %.6f  min = %.6f  #(cos<0.99)=%d" % (cos.mean(), cos.min(), int((cos<0.99).sum())))
print("max abs diff = %.6e  mean abs diff = %.6e" % (float(np.abs(A-B).max()), float(np.abs(A-B).mean())))
# 列出 cos<0.999 的帧
bad = np.where(cos < 0.999)[0]
print("frames with cos<0.999 (%d):" % len(bad))
for i in bad[:60]:
    print("   frame %3d (chunk %2d, f %2d): cos=%.6f  maxabs=%.4e  meanabs=%.4e" % (i, i//13, i%13, cos[i], np.abs(A[i]-B[i]).max(), np.abs(A[i]-B[i]).mean()))
# 每 chunk 的 min cos
print("per-chunk min cos:")
for c in range(n//13):
    seg = cos[c*13:(c+1)*13]
    print("   chunk %2d: min=%.6f mean=%.6f" % (c, seg.min(), seg.mean()))
