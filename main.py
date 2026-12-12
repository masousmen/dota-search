import sys

from search.ranker import Search
from ui.server import serve


if __name__ == "__main__":
    if len(sys.argv) == 1 or "--demo" in sys.argv:
        from search.evaluate import evaluate
        evaluate()
    if "--search" in sys.argv or "--demo" in sys.argv:
        serve(Search())
    elif "--query" in sys.argv:
        for hit in Search().search(" ".join(sys.argv[2:])):
            print(hit["title"], hit["text"], hit["url"], "", sep="\n")
