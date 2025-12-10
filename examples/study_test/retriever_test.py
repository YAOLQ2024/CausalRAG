from causalrag.causal_graph.builder import CausalGraphBuilder
from causalrag.causal_graph.retriever import CausalPathRetriever

docs = [
    "Deforestation reduces carbon capture, increasing atmospheric CO2.",
    "Higher CO2 levels accelerate global warming, exacerbating climate change.",
    "Climate change causes rising sea levels, which leads to coastal flooding.",
    "Coastal flooding damages infrastructure and causes population displacement.",
]

builder = CausalGraphBuilder()
builder.index_documents(docs)

retriever = CausalPathRetriever(builder)

query = "How does deforestation affect the environment?"
nodes = retriever.retrieve_path_nodes(query, top_k=5, max_hops=2)
# nodes_03 = retriever.retrieve_nodes(query, top_k=10, threshold=0.3)

paths = retriever.retrieve_paths(query, max_paths=5)

print("相关节点:", nodes)
print("相关因果路径:")
for p in paths:
    print(" -", " → ".join(p))

builder.save("study_graph.json")
print("图已保存为 study_graph.json")

