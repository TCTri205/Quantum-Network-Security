# Đề Cương Nghiên Cứu: Ứng dụng Quantum SVM trong Phát hiện Xâm nhập Mạng (V2)

## 1. Tên đề tài
Nghiên cứu và Ứng dụng Support Vector Machine Lượng tử (QSVM) với kỹ thuật Giảm chiều dữ liệu Phi tuyến (Autoencoder) cho bài toán Phát hiện Xâm nhập Mạng trên tập dữ liệu NSL-KDD.

## 2. Lý do chọn đề tài
- An ninh mạng ngày càng phức tạp, các phương pháp cổ điển gặp khó khăn với các mẫu tấn công tinh vi.
- Máy tính lượng tử hứa hẹn khả năng xử lý dữ liệu chiều cao thông qua không gian Hilbert, nhưng hiện tại bị giới hạn bởi số lượng Qubits (NISQ era).
- Thách thức lớn nhất: Làm sao nhúng dữ liệu mạng phức tạp (41 đặc trưng) vào máy tính lượng tử nhỏ (4 qubits) mà không mất thông tin quan trọng.

## 3. Mục tiêu
- Xây dựng pipeline xử lý dữ liệu tối ưu cho mô hình lượng tử lai (Hybrid Quantum-Classical).
- Chứng minh hiệu quả của Autoencoder trong việc nén thông tin phi tuyến cho QSVM.
- Đánh giá hiệu năng của QSVM so với SVM cổ điển.

## 4. Phương pháp nghiên cứu
- **Dữ liệu:** NSL-KDD (Benchmark chuẩn).
- **Kỹ thuật nén:** Sử dụng Autoencoder thay vì PCA để giữ cấu trúc phi tuyến.
- **Mô hình lõi:** Quantum Kernel Estimation kết hợp với SVM cổ điển.
- **Chiến lược huấn luyện:** Bagging Ensemble để giải quyết vấn đề quy mô dữ liệu lớn ($N^2$ complexity).

## 5. Kết quả dự kiến
- Một bộ mã nguồn Python hoàn chỉnh triển khai hệ thống.
- Báo cáo so sánh chi tiết giữa:
    1. PCA-QSVM vs AE-QSVM.
    2. Classical SVM vs Quantum SVM.
- Đạt độ chính xác (Accuracy) > 85% và F1-score > 80% trên tập Test+.
