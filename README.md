# Transformers in Action

Repository ini berisi reproduksi kode dan penjelasan teori dari buku **Transformers in Action** karya Nicole Koenigstein (Manning Publications). Dikerjakan untuk Tugas 2 (Enrichment for Deep Learning Classes).

- **Nama:** Rofly Hi M Naser
- **NIM:** 101032300085
- **Program Studi:** Teknik Komputer, Telkom University

Setiap bab dibuat dalam satu notebook Jupyter yang berisi tiga hal:

1. **Rangkuman bab**: poin-poin utama yang dibahas di buku.
2. **Kode**: implementasi konsep-konsep di bab tersebut. Sebagian besar ditulis dari nol (PyTorch/NumPy) supaya cara kerjanya kelihatan, dan sebagian memakai model pretrained dari Hugging Face.
3. **Penjelasan teori**: rumus, intuisi, dan pembahasan hasil eksperimen.

> **Catatan soal kode:** kode resmi buku dilisensikan hanya untuk penggunaan pribadi dan tidak boleh disebar ulang. Karena itu, kode di repository ini bukan salinan dari kode resmi, tapi ditulis ulang sendiri mengikuti topik di setiap bab.

---

## Daftar Isi

| No | Notebook | Topik utama | Status |
|----|----------|-------------|--------|
| 1 | [The Need for Transformers](01.The_Need_for_Transformers.ipynb) | Keterbatasan RNN, attention, multihead attention, Hugging Face pipeline, kapan memakai transformer | ✅ |
| 2 | [A Deeper Look into Transformers](02.A_Deeper_Look_into_Transformers.ipynb) | Embedding, positional encoding, scaled dot-product attention, masking, FFN, residual + LayerNorm, transformer encoder–decoder dari nol | ✅ |
| 3 | [Model Families and Architecture Variants](03.Model_Families_and_Architecture_Variants.ipynb) | Encoder-only vs decoder-only vs encoder–decoder, mini-GPT & mini-BERT, embedding kalimat, dasar RAG, Mixture of Experts | ✅ |
| 4 | [Text Generation Strategies and Prompting Techniques](04.Text_Generation_Strategies_and_Prompting_Techniques.ipynb) | Greedy, beam search, temperature, top-k, top-p, zero/few-shot, Chain-of-Thought, self-consistency, Tree-of-Thought | ✅ |
| 5 | [Preference Alignment and RAG](05.Preference_Alignment_and_Retrieval_Augmented_Generation.ipynb) | Reward model, GRPO (RLHF), DPO, ORPO, reward hacking, BM25, hybrid search (RRF), evaluasi retrieval | ✅ |
| 6 | [Multimodal Models](06.Multimodal_Models.ipynb) | Vision Transformer, CLIP (contrastive), pencarian gambar dengan teks, video ruang–waktu, log-mel spectrogram & audio transformer | ✅ |
| 7 | Efficient and Specialized Small Language Models | SLM, klasifikasi teks, fine-tuning Gemma 3 | ⏳ |
| 8 | Training and Evaluating LLMs | Hyperparameter tuning, experiment tracking, LoRA, QLoRA | ⏳ |
| 9 | Optimizing and Scaling LLMs | Pruning, distillation, sharding, quantization, FlashAttention, RoPE | ⏳ |
| 10 | Ethical and Responsible LLMs | Bias, interpretability (Captum, LIME), safeguarding dari jailbreak | ⏳ |

---

## Gambaran Isi Tiap Bab

### Part 1 — Fondasi transformer

**Bab 1 — The Need for Transformers.** Membahas kenapa transformer muncul. Model seq2seq berbasis RNN memadatkan seluruh kalimat ke satu vektor dan bekerja sekuensial, sehingga informasi dari awal kalimat cepat hilang dan training susah diparalelkan. Transformer menggantinya dengan attention yang menghubungkan semua token secara langsung. Di notebook ini ada eksperimen gradien RNN, attention dari nol dengan NumPy, multihead attention yang dicocokkan dengan versi PyTorch, dan perbandingan biaya waktu/memori attention vs RNN.

**Bab 2 — A Deeper Look into Transformers.** Membongkar seluruh komponen arsitektur transformer: embedding, positional encoding sinusoidal, scaled dot-product attention, padding dan causal mask, position-wise feed-forward network, serta residual connection dan layer normalization. Semua komponen ditulis dari nol lalu digabung jadi transformer encoder–decoder kecil yang dilatih untuk membalik urutan angka, lengkap dengan visualisasi cross-attention-nya.

### Part 2 — Transformer generatif

**Bab 3 — Model Families and Architecture Variants.** Bagaimana arsitektur encoder–decoder dipecah jadi keluarga model: encoder-only seperti BERT untuk memahami teks, decoder-only seperti GPT untuk generasi, dan encoder–decoder seperti T5. Di notebook ini aku melatih mini-GPT dan mini-BERT pada korpus mainan berbahasa Indonesia, membandingkan keduanya pada tugas isi-kata-kosong, membuat embedding kalimat untuk pencarian, membangun retriever TF-IDF sebagai dasar RAG, dan mengimplementasikan layer Mixture of Experts dengan load-balancing loss.

**Bab 4 — Text Generation Strategies and Prompting Techniques.** Cara model memilih token berikutnya dan cara mengarahkan model lewat prompt. Greedy, beam search, temperature, top-k, dan top-p ditulis dari nol lalu diukur trade-off kualitas vs keragamannya. Teknik prompting (zero-shot, few-shot, Chain-of-Thought, self-consistency) dicoba pada LLM kecil di Colab, dan Tree-of-Thought disimulasikan sebagai pencarian pohon pada permainan 24.

**Bab 5 — Preference Alignment and RAG.** Cara menyelaraskan output model dengan preferensi manusia dan cara memberi model pengetahuan dari luar. Di notebook ini aku melatih reward model Bradley–Terry dari data preferensi yang berisik, lalu membandingkan tiga metode alignment yang ditulis dari nol (GRPO, DPO, ORPO), termasuk contoh reward hacking saat penalti KL dilepas. Bagian RAG membahas chunking, BM25, hybrid search dengan Reciprocal Rank Fusion, dan evaluasi retrieval dengan recall@k dan MRR.

### Part 3 — Model khusus dan produksi

**Bab 6 — Multimodal Models.** Transformer untuk gambar, video, dan audio. Notebook ini membangun Vision Transformer dari nol, model mini bergaya CLIP yang menyatukan gambar dan teks (termasuk uji zero-shot pada kombinasi yang belum pernah dilihat), pencarian gambar dengan teks sebagai dasar RAG multimodal, model video dengan attention di dimensi waktu, dan audio transformer di atas log-mel spectrogram yang dihitung dari nol.

**Bab 7 — Efficient and Specialized Small Language Models.** Pemakaian model bahasa kecil yang efisien untuk tugas spesifik, termasuk fine-tuning.

**Bab 8 — Training and Evaluating LLMs.** Proses training dan evaluasi LLM, termasuk fine-tuning hemat parameter seperti LoRA dan QLoRA.

**Bab 9 — Optimizing and Scaling LLMs.** Teknik membuat model lebih kecil dan cepat (pruning, distillation, quantization) serta teknik scaling seperti sharding dan perpanjangan konteks.

**Bab 10 — Ethical and Responsible LLMs.** Bias, interpretabilitas model, dan cara mengamankan LLM dari penyalahgunaan.

---

## Cara Menjalankan

**Google Colab (paling gampang):** klik tombol *Open in Colab* di bagian atas setiap notebook. Semua notebook Bab 1–6 cukup dijalankan di CPU. Bagian yang memakai LLM (Qwen2.5-0.5B) akan lebih cepat dengan GPU, tapi tetap bisa jalan di CPU.

**Lokal:**

```bash
git clone https://github.com/roplyhmn/Transformers-in-Action.git
cd Transformers-in-Action
pip install -r requirements.txt
jupyter notebook
```

Bagian yang memakai model Hugging Face butuh koneksi internet untuk download model saat pertama kali dijalankan.

## Struktur Repository

```
Transformers-in-Action/
├── 01.The_Need_for_Transformers.ipynb
├── 02.A_Deeper_Look_into_Transformers.ipynb
├── 03.Model_Families_and_Architecture_Variants.ipynb
├── 04.Text_Generation_Strategies_and_Prompting_Techniques.ipynb
├── 05.Preference_Alignment_and_Retrieval_Augmented_Generation.ipynb
├── 06.Multimodal_Models.ipynb
├── ...                      (bab berikutnya)
├── requirements.txt
└── README.md
```

## Referensi

- Koenigstein, N. *Transformers in Action*. Manning Publications.
- Vaswani, A. et al. (2017). *Attention Is All You Need*. NeurIPS.
- Dokumentasi Hugging Face Transformers: https://huggingface.co/docs/transformers
