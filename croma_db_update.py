import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb.errors import NotFoundError
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_classic.storage import LocalFileStore, EncoderBackedStore
import hashlib
import os
import json
import pickle
from tqdm import tqdm


# --- Ayarlar ---
CHROMA_HOST = "localhost"  # Sadece ana bilgisayar adı
CHROMA_PORT = 8000  # Sadece port numarası
COLLECTION_NAME = "parent_ret_test"
FILE_PATH = "./database/"  # Kendi dosyanızın adı

BATCH_SIZE = 1000
# BATCH AYARI
# Neden 100? Çünkü 1 Parent belge ortalama 3-5 Child parça çıkarır.
# 100 Parent * 5 Child = 500 Vektör yapar. Bu sayı Chroma limitinin (5461) çok altındadır, güvenlidir.


def db_update():

    # 4. ChromaDB İstemcisi Oluşturma ve Bağlanma
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    print(f"Eski koleksiyon ({COLLECTION_NAME}) siliniyor...")
    try:
        # Silme işlemini dene
        client.delete_collection(COLLECTION_NAME)
        print("Silme başarılı.")
    except NotFoundError:
        # Eğer koleksiyon yoksa (ilk çalıştırma), hatayı yoksay ve devam et
        print("Koleksiyon zaten mevcut değil. Yeni koleksiyon oluşturulacak.")
    # 5. Chroma Veri Deposu Oluşturma (Bağlantılı)
    # Vektörler bu koleksiyona yüklenir.
    parent_ret, bm25_retriever = get_retrievers(
        FILE_PATH, client=client, collection_name=COLLECTION_NAME, bm_ret=False
    )

    print(
        f"Vektörler başarıyla Docker sunucusundaki '{COLLECTION_NAME}' koleksiyonuna yüklendi."
    )
    # 5. Sorgu Hazırlama (Retrieval)
    return parent_ret


# Helper fonksiyon (Değişmedi)
def generate_stable_id(doc):
    # Kaynak yolunu her zaman tam yol (absolute path) haline getiriyoruz.
    # Böylece "./data/file.json" ile "/home/user/data/file.json" aynı sayılır.
    abs_source = os.path.abspath(doc.metadata["source"])

    unique_string = f"{abs_source}_{doc.page_content}"
    return hashlib.md5(unique_string.encode("utf-8")).hexdigest()


def get_retrievers(
    file_dir_path: str, client: chromadb.HttpClient, collection_name: str, bm_ret=False
):
    """
    Hem veritabanını günceller hem de hazır retriever'ları döndürür.
    BM25'i pickle ile cache'ler.
    """

    # --- AYARLAR ---
    fs_store_path = "./parent_docs_store"
    bm25_cache_path = "./bm25_retriever.pkl"  # BM25 Cache dosyası

    if not os.path.exists(fs_store_path):
        os.makedirs(fs_store_path)

    # 1. Ham Dosya Deposu (Sadece byte tutar)
    fs_store = LocalFileStore(fs_store_path)

    # 2. Akıllı Depo (Document nesnelerini byte'a çevirip fs_store'a verir)
    # EncoderBackedStore: Nesne <-> Byte dönüşümünü yönetir.
    store = EncoderBackedStore(fs_store, lambda x: x, pickle.dumps, pickle.loads)

    embedding_function = HuggingFaceEmbeddings(
        model_name="paraphrase-multilingual-mpnet-base-v2"
    )

    vectorstore = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embedding_function,
    )

    # --- VERİ YÜKLEME KONTROLÜ ---
    # Eğer BM25 kapalıysa veya Cache varsa, ve sadece PDR lazımsa
    # JSON okuma işlemini atlayabiliriz (Performans için kritik)
    # Ancak burada güncelleme mantığı olduğu için dosyaları tarıyoruz.

    all_documents = []
    # Dosyaları oku (Bu kısım büyük veri setlerinde yavaşlayabilir)
    print("Dosya sistemi taranıyor...")
    for filename in os.listdir(file_dir_path):
        if filename.endswith(".json"):
            file_path = os.path.join(file_dir_path, filename)
            abs_file_path = os.path.abspath(file_path)
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for item in data.get("data", []):
                for paragraph_data in item.get("paragraphs", []):
                    context_text = paragraph_data.get("context")
                    title = item.get("title", "Bilinmeyen Başlık")
                    if context_text:
                        all_documents.append(
                            Document(
                                page_content=context_text,
                                metadata={
                                    "source": abs_file_path,
                                    "title": title,
                                },  # file_path yerine abs_file_path
                            )
                        )

    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400)
    print(f"Ham belge sayısı: {len(all_documents)}. Parent Splitter uygulanıyor...")

    # ADIM 1: Belgeleri önce biz bölüyoruz!
    # Böylece 3000 karakterlik bir belge varsa 2'ye ayrılıyor ve listeye 2 belge olarak giriyor.
    # Bu sayede her parçaya ayrı ID verebileceğiz.
    if all_documents:
        all_documents = parent_splitter.split_documents(all_documents)

    print(f"Split sonrası işlenecek toplam Parent Belge: {len(all_documents)}")

    # Ana Retriever'ı Başlat (Veri yüklemesek bile bu çalışır çünkü store diskte)
    pdr_retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
    )
    # --- DEDUPLICATION & UPDATE ---
    existing_keys = set(store.yield_keys())
    seen_ids = set(existing_keys)  # Batch içi tekrarı önlemek için

    docs_to_add = []
    ids_to_add = []

    for doc in all_documents:
        # Artık doc, split edilmiş bir parça. Buna ID üretiyoruz.
        doc_id = generate_stable_id(doc)

        if doc_id in seen_ids:
            continue

        docs_to_add.append(doc)
        ids_to_add.append(doc_id)
        seen_ids.add(doc_id)

    # --- YÜKLEME ---

    # Güvenlik kontrolü
    assert len(docs_to_add) == len(ids_to_add), "HATA: Belge ve ID sayıları eşit değil!"

    if docs_to_add:
        print(f"📥 Toplam {len(docs_to_add)} belge {len(ids_to_add)} ID ile işlenecek.")

        total_docs = len(docs_to_add)

        # tqdm kütüphanesi varsa ilerleme çubuğu gösterir, yoksa normal print kullanırız.
        try:

            iterator = tqdm(
                range(0, total_docs, BATCH_SIZE), desc="Vektör DB Güncelleniyor"
            )
        except ImportError:
            iterator = range(0, total_docs, BATCH_SIZE)

        try:
            for i in iterator:
                # Listeyi dilimliyoruz (Slicing)
                batch_docs = docs_to_add[i : i + BATCH_SIZE]
                batch_ids = ids_to_add[i : i + BATCH_SIZE]

                # Sadece bu dilimi gönderiyoruz
                pdr_retriever.add_documents(batch_docs, ids=batch_ids)

                # (Opsiyonel) Tqdm yoksa ara sıra bilgi ver
                if isinstance(iterator, range) and i % 1000 == 0:
                    print(f"İlerleme: {i}/{total_docs}")

            print("✅ Tüm yükleme başarıyla tamamlandı.")

            # Cache temizleme
            if os.path.exists(bm25_cache_path):
                os.remove(bm25_cache_path)
                print("Veri değiştiği için BM25 önbelleği temizlendi.")

        except Exception as e:
            print(f"❌ Kritik Hata (Batch sırasında): {str(e)}")
            # Hata olsa bile şu ana kadar yüklenenler DB'de kalır (LocalFileStore ve Chroma kalıcıdır)
    else:
        print("✅ Veritabanı güncel. Yeni ekleme yok.")

    # --- BM25 RETRIEVER KURULUMU ---
    bm25_retriever_obj = None

    if bm_ret:
        # 1. Önce Cache kontrol et (Hız için)
        if os.path.exists(bm25_cache_path):
            print("🚀 BM25 Cache'den yükleniyor...")
            with open(bm25_cache_path, "rb") as f:
                bm25_retriever_obj = pickle.load(f)
        else:
            # 2. Cache yoksa oluştur ve kaydet
            print("⚙️ BM25 İndeksi oluşturuluyor (Bu işlem sürebilir)...")
            if all_documents:
                bm25_retriever_obj = BM25Retriever.from_documents(all_documents)
                bm25_retriever_obj.k = 10

                # Cache'e kaydet
                with open(bm25_cache_path, "wb") as f:
                    pickle.dump(bm25_retriever_obj, f)
            else:
                print("⚠️ Uyarı: BM25 için doküman bulunamadı.")

    return pdr_retriever, bm25_retriever_obj


if __name__ == "__main__":
    vectorstore = db_update()
