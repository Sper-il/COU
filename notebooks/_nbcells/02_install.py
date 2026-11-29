# === 2. Cài đặt môi trường ===

# KHÔNG cài lại torch: Colab đã có sẵn torch build sẵn cho CUDA. Cài lại sẽ
# làm mất hỗ trợ GPU và notebook sẽ chạy rất chậm.
!pip install -q pandas numpy scikit-learn matplotlib PyYAML joblib seaborn
