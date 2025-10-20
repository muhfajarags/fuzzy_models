"""
Comprehensive example demonstrating various fuzzy clustering algorithms
from the fuzzy_models package.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_circles
from fuzzy_models import (
    PFCM, pfcm, EKM, MiniBatchEKM, FCM, PCM, MEFC,
    csiFCM, C_PCM, siibFCM, FWPCM, iFCM, EM_iFCM, vFCM
)

# Set random seed for reproducibility
np.random.seed(42)

print("=== Fuzzy Models Clustering Algorithms Demo ===\n")

# Generate sample datasets
print("Generating sample datasets...")
X_blobs, y_blobs = make_blobs(n_samples=300, centers=3, cluster_std=1.5, random_state=42)
X_circles, y_circles = make_circles(n_samples=300, noise=0.1, factor=0.3, random_state=42)

print(f"Blobs dataset: {X_blobs.shape}")
print(f"Circles dataset: {X_circles.shape}\n")

# 1. PFCM (Possibilistic Fuzzy C-Means) - New class-based interface
print("1. PFCM (Possibilistic Fuzzy C-Means) - Class-based")
pfcm_model = PFCM(n_clusters=3, m=2.0, random_state=42).fit(X_blobs)
print(f"   Centers shape: {pfcm_model.cluster_centers_.shape}")
print(f"   Membership shape: {pfcm_model.membership_.shape}")
print(f"   Typicality shape: {pfcm_model.typicality_.shape}\n")

# 1b. PFCM (Legacy function interface)
print("1b. PFCM (Legacy function interface)")
cntr, U, T, obj = pfcm(X_blobs, c=3, expo=2, max_iter=100)
print(f"   Centers shape: {cntr.shape}, Membership shape: {U.shape}, Typicality shape: {T.shape}\n")

# 2. EKM (Equilibrium K-Means) - Class-based interface
print("2. EKM (Equilibrium K-Means)")
ekm_model = EKM(n_clusters=3, random_state=42).fit(X_blobs)
print(f"   Centers shape: {ekm_model.cluster_centers_.shape}")
print(f"   Labels shape: {ekm_model.labels_.shape}\n")

# 3. MiniBatch EKM
print("3. MiniBatch EKM")
mb_ekm = MiniBatchEKM(n_clusters=3, random_state=42).fit(X_blobs)
print(f"   Centers shape: {mb_ekm.cluster_centers_.shape}\n")

# 4. FCM (Fuzzy C-Means)
print("4. FCM (Fuzzy C-Means)")
fcm_model = FCM(n_clusters=3, m=2.0, random_state=42).fit(X_blobs)
print(f"   Centers shape: {fcm_model.cluster_centers_.shape}")
print(f"   Membership shape: {fcm_model.membership_.shape}\n")

# 5. PCM (Possibilistic C-Means)
print("5. PCM (Possibilistic C-Means)")
pcm_model = PCM(n_clusters=3, m=2.0, random_state=42).fit(X_blobs)
print(f"   Centers shape: {pcm_model.cluster_centers_.shape}")
print(f"   Membership shape: {pcm_model.membership_.shape}\n")

# 6. MEFC (Maximum-Entropy Fuzzy Clustering)
print("6. MEFC (Maximum-Entropy Fuzzy Clustering)")
mefc_model = MEFC(n_clusters=3, beta=1.0, random_state=42).fit(X_blobs)
print(f"   Centers shape: {mefc_model.cluster_centers_.shape}")
print(f"   Membership shape: {mefc_model.membership_.shape}\n")

# 7. iFCM (Improved FCM)
print("7. iFCM (Improved FCM)")
ifcm_model = iFCM(n_clusters=3, m=2.0, granularity=0.1, random_state=42).fit(X_blobs)
print(f"   Centers shape: {ifcm_model.cluster_centers_.shape}")
print(f"   Membership shape: {ifcm_model.membership_.shape}\n")

# 8. csiFCM (Cluster Size Independent FCM)
print("8. csiFCM (Cluster Size Independent FCM)")
csifcm_model = csiFCM(n_clusters=3, m=2.0, random_state=42).fit(X_blobs)
print(f"   Centers shape: {csifcm_model.cluster_centers_.shape}")
print(f"   Membership shape: {csifcm_model.membership_.shape}\n")

# 9. C_PCM (Constrained Possibilistic C-Means)
print("9. C_PCM (Constrained Possibilistic C-Means)")
c_pcm_model = C_PCM(n_clusters=3, m=2.0, random_state=42).fit(X_blobs)
print(f"   Centers shape: {c_pcm_model.cluster_centers_.shape}")
print(f"   Membership shape: {c_pcm_model.membership_.shape}\n")

# 10. siibFCM (Size Independent Imbalanced FCM)
print("10. siibFCM (Size Independent Imbalanced FCM)")
siibfcm_model = siibFCM(n_clusters=3, m=2.0, random_state=42).fit(X_blobs)
print(f"    Centers shape: {siibfcm_model.cluster_centers_.shape}")
print(f"    Membership shape: {siibfcm_model.membership_.shape}\n")

# 11. FWPCM (Fuzzy Weighted Possibilistic C-Means)
print("11. FWPCM (Fuzzy Weighted Possibilistic C-Means)")
fwpcm_model = FWPCM(n_clusters=3, m=2.0, random_state=42).fit(X_blobs)
print(f"    Centers shape: {fwpcm_model.cluster_centers_.shape}")
print(f"    Membership shape: {fwpcm_model.membership_.shape}\n")

# 12. EM_iFCM (Edge-Modified iFCM)
print("12. EM_iFCM (Edge-Modified iFCM)")
em_ifcm_model = EM_iFCM(n_clusters=3, m=2.0, random_state=42).fit(X_blobs)
print(f"    Centers shape: {em_ifcm_model.cluster_centers_.shape}")
print(f"    Membership shape: {em_ifcm_model.membership_.shape}\n")

# 13. vFCM (Variable Fuzzifier FCM)
print("13. vFCM (Variable Fuzzifier FCM)")
vfcm_model = vFCM(n_clusters=3, m_initial=2.0, m_final=1.5, random_state=42).fit(X_blobs)
print(f"    Centers shape: {vfcm_model.cluster_centers_.shape}")
print(f"    Membership shape: {vfcm_model.membership_.shape}\n")

print("=== Demo completed successfully! ===")
print("\nAll algorithms from fuzzy_models package have been demonstrated.")
print("Each algorithm offers different strengths:")
print("- PFCM: Combines fuzzy and possibilistic clustering (now with class interface)")
print("- EKM: Equilibrium-based clustering for imbalanced data")
print("- FCM: Classic fuzzy clustering")
print("- PCM: Possibilistic clustering (robust to noise)")
print("- MEFC: Maximum entropy approach")
print("- iFCM: Improved FCM with better initialization")
print("- csiFCM: Cluster size independent")
print("- C_PCM: Constrained possibilistic clustering")
print("- siibFCM: Size independent imbalanced clustering")
print("- FWPCM: Fuzzy weighted possibilistic clustering")
print("- EM_iFCM: Edge-modified improved FCM")
print("- vFCM: Variable fuzzifier fuzzy clustering")
