from finlake.rag.hybrid_index import HybridDocumentIndex


def main() -> None:
    index = HybridDocumentIndex()
    if index.index_path.exists():
        count = index.load()
        print(f"[LOADED] Existing hybrid index with {count} chunks.")
    else:
        count = index.build_from_manifest()
        print(f"[BUILT] Indexed {count} page chunks into {index.index_path}")

    sample_query = "What drove net interest margin and lending competition?"
    print(f"\nQuery: {sample_query}")
    for hit in index.search(sample_query, top_k=3):
        print(
            f"  • [{hit.original_filename} | p.{hit.page_number}] "
            f"rrf={hit.rrf_score} (kw=#{hit.keyword_rank}, sem=#{hit.semantic_rank})"
        )
        print(f"    {hit.snippet[:160]}...")


if __name__ == "__main__":
    main()