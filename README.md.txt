# Evaluasi Ulang Neural Collaborative Filtering pada MovieLens 1M

Kode penelitian UTS Sistem Cerdas oleh GHYNA NURIDA MUTHMAINNAH (NIM 2405090060).
Membandingkan replikasi NeuMF dengan ensemble EASE^R + iALS, serta pengaruh informasi urutan waktu.

## Kebutuhan
Python 3.12, numpy, pandas, scipy, jax[cpu]

## Data
Letakkan berkas pembagian data NCF di folder `ncf/Data/` (`ml-1m.train.rating`, `ml-1m.test.rating`, `ml-1m.test.negative`):

    git clone https://github.com/hexiangnan/neural_collaborative_filtering.git ncf

Salinan di Kaggle: https://www.kaggle.com/datasets/gauravniranjan/movielens-1m-dataset

## Urutan menjalankan
1. `python tune.py` (ItemPop, ItemKNN, EASE^R, RP3beta pada data validasi)
2. `python tune2.py` (pembobotan kebaruan, iALS)
3. `python tune3.py` (transisi item, bobot ensemble)
4. `python final.py` (evaluasi data uji, bootstrap, peringkat penuh)
5. `python neumf.py 16 20`, lalu `python neu_full.py` (replikasi NeuMF)
6. `python sub.py` dan `python pair.py` (analisis jeda waktu, uji selisih)

## Hasil ringkas (HR@10 / NDCG@10)
| Model | HR@10 | NDCG@10 |
| --- | --- | --- |
| NeuMF (replikasi) | 0,6843 | 0,4097 |
| EASE^R | 0,7174 | 0,4504 |
| Ensemble A (EASE^R + iALS) | 0,7253 | 0,4515 |
| Ensemble B (memakai waktu) | 0,8139 | 0,5984 |