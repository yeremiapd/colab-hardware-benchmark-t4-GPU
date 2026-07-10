import tensorflow as tf
import time
import os
import psutil

# 1. Analisis Ketersediaan Perangkat Komputasi
print("=== ANALISIS INFRASTRUKTUR GOOGLE COLAB ===")
gpu_devices = tf.config.list_physical_devices('GPU')
if gpu_devices:
    print(f"Akselerator Tersedia: GPU ({tf.test.gpu_device_name()})")
    # Perintah sistem untuk cek detail GPU Nvidia
    !nvidia-smi --query-gpu=gpu_name,memory.total,memory.free --format=csv
else:
    print("Akselerator Tidak Tersedia: Berjalan di mode CPU.")

# Cek Kapasitas Sistem RAM (CPU RAM)
ram_info = psutil.virtual_memory()
print(f"Total Sistem RAM: {ram_info.total / (1024**3):.2f} GB")

print("\n=== MEMUAT DATASET & SIMULASI WORKLOAD ===")
# 2. Memuat Dataset CIFAR-10 (50.000 data latih, 10.000 data uji)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

# 3. Membangun Arsitektur CNN Sederhana
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 4. Pengukuran Waktu Eksekusi Pelatihan Model (Benchmarking)
print("\n=== MEMULAI PELATIHAN MODEL (PROSES KOMPUTASI) ===")
start_time = time.time()

# Menjalankan 5 Epoch untuk mengukur rata-rata waktu per epoch
history = model.fit(x_train, y_train, epochs=5, batch_size=64, validation_data=(x_test, y_test))

end_time = time.time()
total_duration = end_time - start_time
avg_per_epoch = total_duration / 5

print("\n=== HASIL ANALISIS KESESUAIAN ===")
print(f"Total Waktu Pelatihan (5 Epoch): {total_duration:.2f} detik")
print(f"Rata-rata Waktu Per Epoch: {avg_per_epoch:.2f} detik")

# Cek Konsumsi RAM Akhir setelah training
ram_used = psutil.virtual_memory().used
print(f"RAM Terpakai Setelah Komputasi: {ram_used / (1024**3):.2f} GB")
