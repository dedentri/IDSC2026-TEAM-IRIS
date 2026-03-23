# PROJECT DIRECTORY OVERVIEW (EN)
This repository contains the implementation, experimentation, and deployment components of a deep learning model for glaucoma detection and image quality assessment.

---
## FILE DESCRIPTIONS

### 1. app.py
This file is used to run the model through a **Streamlit web application**.
It allows users to perform inference and test the model interactively.

---
### 2. Image Files (img)

This folder contains:
* Evaluation result visualizations (e.g., metrics, plots)
* Supporting images and important resources related to the project

---
### 3. glaucoma-dataset-hygd-a-gold-standard-hybrid.ipynb

This notebook contains:
* Full documentation of the model development process
* Data preprocessing steps
* Model architecture and training process
* Evaluation results
* Final conclusions

---
### 4. TABLE OF CONTENT.txt

This file provides:
* A structured overview of the entire project workflow
* Key steps from data preprocessing to domain shift testing

---
### 5. running_streamlit_localtunnel.ipynb

This notebook is used to:
* Run the Streamlit app (`app.py`) in **Google Colab**
* Expose the app online using **LocalTunnel**
* Allow public access without requiring a VPS deployment

---
### 6. Model Files
The repository includes two saved model formats:

* **glaucoma_hybrid.weights.h5**
  Contains the trained model weights

* **glaucoma_hybrid_model.keras**
  Contains the complete model (architecture + weights)
These models are ready for inference and deployment.

---
## NOTES
* Make sure all dependencies are installed before running the application
* For online deployment via Colab, use the provided LocalTunnel notebook
* The notebook file serves as the main reference for understanding the full pipeline

------------------------------------------------------------------------------------------

# PENJELASAN DIREKTORI PROYEK (ID)
Repositori ini berisi implementasi, eksperimen, serta komponen deployment dari model deep learning untuk deteksi glaukoma dan penilaian kualitas citra.

---
## DESKRIPSI FILE

### 1. app.py
File ini digunakan untuk menjalankan model melalui **aplikasi web berbasis Streamlit**.
Pengguna dapat melakukan pengujian (inference) model secara interaktif.

---
### 2. File Gambar (img)

Folder ini berisi:
* Visualisasi hasil evaluasi (misalnya grafik, metrik, dll)
* Gambar pendukung dan sumber penting terkait proyek

---
### 3. glaucoma-dataset-hygd-a-gold-standard-hybrid.ipynb

Notebook ini berisi:
* Dokumentasi lengkap proses pembangunan model
* Tahapan preprocessing data
* Arsitektur model dan proses training
* Hasil evaluasi
* Kesimpulan akhir

---
### 4. TABLE OF CONTENT.txt

File ini berisi:
* Gambaran umum alur proyek secara terstruktur
* Langkah-langkah utama mulai dari preprocessing hingga pengujian domain shifting

---
### 5. running_streamlit_localtunnel.ipynb

Notebook ini digunakan untuk:
* Menjalankan aplikasi Streamlit (`app.py`) di **Google Colab**
* Menggunakan **LocalTunnel** agar aplikasi dapat diakses secara online
* Tanpa perlu deployment menggunakan VPS

---
### 6. File Model

Repositori ini menyediakan dua format model yang telah disimpan:

* **glaucoma_hybrid.weights.h5**
  Berisi bobot (weights) model hasil training

* **glaucoma_hybrid_model.keras**
  Berisi model lengkap (arsitektur + weights)

Model ini siap digunakan untuk inference maupun deployment.

---
## CATATAN
* Pastikan semua dependency telah terinstall sebelum menjalankan proyek
* Gunakan notebook LocalTunnel untuk menjalankan aplikasi secara online
* Notebook utama dapat dijadikan referensi untuk memahami keseluruhan pipeline

---

