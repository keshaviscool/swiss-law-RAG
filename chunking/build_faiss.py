"""
modal_build_vectorstore.py

Usage
-----
# Upload docstores + build FAISS index (default):
  modal run chunking/build_faiss.py

# Build only (docstores already uploaded):
  modal run chunking/build_faiss.py -- --mode build

# Download finished vectorstore to local disk:
  modal run chunking/build_faiss.py -- --mode download

# Download to a custom local path:
  modal run chunking/build_faiss.py -- --mode download --local-dir ./my_index
"""

import os
import pickle
from pathlib import Path

import modal

# ---------------------------------------------------------------------------
# Modal primitives
# ---------------------------------------------------------------------------

APP_NAME = "faiss-vectorstore-builder"
VOLUME_NAME = "docstore-vol"
GPU = "B200"          # change to "T4" / "A100" as needed

VOLUME_MOUNT   = "/data"
DOCSTORE_DIR   = f"{VOLUME_MOUNT}/docstores"
VECTORSTORE_DIR = f"{VOLUME_MOUNT}/vectorstore"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# ---------------------------------------------------------------------------
# Container image
# ---------------------------------------------------------------------------

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "langchain",
        "langchain-community",
        "langchain-huggingface",
        "faiss-cpu",
        "sentence-transformers",
        "torch",
        "transformers",
        "huggingface_hub",
        "tqdm"
    )
)

# ---------------------------------------------------------------------------
# Single entrypoint with --mode flag
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(mode: str = "upload-and-build", local_dir: str = "./vectorstore"):
    """
    mode:
      upload-and-build  (default) – upload .pkl files then build the FAISS index
      build             – skip upload, just (re)build the index
      download          – pull the finished vectorstore to local disk
    """
    if mode == "upload-and-build":
        _upload_docstores()
        build_vectorstore.remote()
        print("\n✅  Build complete. Download with:")
        print("   modal run chunking/build_faiss.py -- --mode download\n")

    elif mode == "build":
        build_vectorstore.remote()
        print("\n✅  Build complete. Download with:")
        print("   modal run chunking/build_faiss.py -- --mode download\n")

    elif mode == "download":
        _download_vectorstore(local_dir)

    elif mode == "upload":
        _upload_docstores()
        print("✅ Upload done. Check with: modal volume ls docstore-vol")

    else:
        raise ValueError(f"Unknown mode '{mode}'. Choose: upload-and-build | build | download")


# ---------------------------------------------------------------------------
# Helper: upload local .pkl files to the volume
# ---------------------------------------------------------------------------

def _upload_docstores():
    local_glob = Path("output/")
    pkl_files = list(local_glob.glob("*.pkl"))

    if not pkl_files:
        raise FileNotFoundError(
            f"No .pkl files found in {local_glob.resolve()}. "
            "Make sure abs_docstore.pkl and art_docstore.pkl are there."
        )

    print(f"Uploading {len(pkl_files)} file(s) to Modal Volume '{VOLUME_NAME}' …")
    with vol.batch_upload(force=True) as batch:
        for pkl_path in pkl_files:
            dest = f"docstores/{pkl_path.name}"
            print(f"  {pkl_path.name}  →  {VOLUME_MOUNT}/{dest}")
            batch.put_file(str(pkl_path), dest)

    print("Upload complete.\n")


# ---------------------------------------------------------------------------
# Helper: download finished vectorstore from volume to local disk
# ---------------------------------------------------------------------------

def _download_vectorstore(local_dir: str):
    out = Path(local_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Downloading vectorstore to '{out.resolve()}' …")
    for fname in ("index.faiss", "index.pkl"):
        remote_path = f"vectorstore/{fname}"
        local_path = out / fname
        try:
            data = b"".join(vol.read_file(remote_path))
            local_path.write_bytes(data)
            print(f"  ✓  {fname}  ({len(data) / 1024:.1f} KB)")
        except Exception as e:
            print(f"  ✗  {fname} — {e}")

    print(f"\n✅  Vectorstore saved to: {out.resolve()}")
    print("""
Load it locally with:

    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={"device": "mps"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectorstore = FAISS.load_local(
        "./vectorstore",
        embeddings,
        allow_dangerous_deserialization=True,
    )
""")


# ---------------------------------------------------------------------------
# GPU job: embed + build FAISS index
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu=GPU,
    volumes={VOLUME_MOUNT: vol},
    timeout=60 * 60,
    memory=16384,
)
def build_vectorstore():
    import torch
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}  |  GPU: {torch.cuda.get_device_name(0) if device == 'cuda' else 'n/a'}")

    # --- load docstores ---
    docstore_path = Path(DOCSTORE_DIR)
    all_docs = []

    for pkl_name in ("abs_docstore.pkl", "art_docstore.pkl"):
        pkl_file = docstore_path / pkl_name
        if not pkl_file.exists():
            raise FileNotFoundError(
                f"{pkl_name} not found at {pkl_file}. Did you run the upload step?"
            )
        with open(pkl_file, "rb") as f:
            data = pickle.load(f)

        if isinstance(data, list):
            docs = data
        elif isinstance(data, dict):
            docs = list(data.values())
        elif hasattr(data, "_dict"):          # LangChain InMemoryDocstore
            docs = list(data._dict.values())
        else:
            raise TypeError(f"Unexpected docstore type in {pkl_name}: {type(data)}")

        print(f"  Loaded {len(docs):,} documents from {pkl_name}")
        all_docs.extend(docs)

    print(f"\nTotal documents to embed: {len(all_docs):,}")

    # --- embed ---
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 128},
    )

    # --- build ---
    print("Building FAISS index …")
    vectorstore = FAISS.from_documents(all_docs, embeddings)

    # --- save ---
    os.makedirs(VECTORSTORE_DIR, exist_ok=True)
    vectorstore.save_local(VECTORSTORE_DIR)
    vol.commit()

    print(f"\n✅  Vectorstore saved to volume at {VECTORSTORE_DIR}")
    for f in Path(VECTORSTORE_DIR).iterdir():
        print(f"    {f.name}  ({f.stat().st_size / 1024:.1f} KB)")