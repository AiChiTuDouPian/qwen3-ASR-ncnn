# 通用两文件余弦对比（按 1024 维 reshape）
import sys, numpy as np
A = np.fromfile(sys.argv[1], np.float32)
B = np.fromfile(sys.argv[2], np.float32)
print(f"[info] A={A.size} B={B.size}")
n = min(A.size, B.size) // 1024
A = A[:n*1024].reshape(n, 1024); B = B[:n*1024].reshape(n, 1024)
gc = A - A.mean(); cc = B - B.mean()
print("overall cosine = %.6f" % float(np.dot(gc.ravel(), cc.ravel()) / (np.linalg.norm(gc.ravel())*np.linalg.norm(cc.ravel())+1e-12)))
print("max abs diff = %.6e  mean abs diff = %.6e" % (float(np.abs(A-B).max()), float(np.abs(A-B).mean())))
cos = np.sum(A*B, 1) / (np.linalg.norm(A, axis=1)*np.linalg.norm(B, axis=1) + 1e-12)
print("per-frame mean cosine = %.6f  min = %.6f" % (cos.mean(), cos.min()))
for i in (0, 1, n//2, n-2, n-1):
    print("   frame %d: cos=%.6f  maxabs=%.4e" % (i, cos[i], np.abs(A[i]-B[i]).max()))
