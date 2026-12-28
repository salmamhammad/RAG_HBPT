import arxiv
from memory.paper_indexer import PaperIndexer

def fetch_and_index_arxiv(query, max_results=50, chroma_manager=None):
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    papers = []
    for r in client.results(search):
        papers.append({
            "id": r.entry_id.split("/")[-1],
            "title": r.title,
            "abstract": r.summary,
            "authors": ", ".join(a.name for a in r.authors),
            "year": r.published.year,
            "url": r.entry_id,
        })
    if chroma_manager:
        PaperIndexer(chroma_manager).add_papers(papers)
    return papers