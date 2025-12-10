"""
Script to inspect nodes in the causal graph.
This helps you see the actual node text, variants, and check for case sensitivity issues.
"""

import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from causalrag import CausalRAGPipeline

def inspect_graph_nodes(pipeline):
    """Inspect all nodes in the causal graph"""
    graph_builder = pipeline.graph_builder
    graph = graph_builder.get_graph()
    
    print("=" * 80)
    print("Causal Graph Node Inspection")
    print("=" * 80)
    
    print(f"\nTotal nodes: {graph.number_of_nodes()}")
    print(f"Total edges: {graph.number_of_edges()}")
    
    print("\n" + "=" * 80)
    print("All Nodes (with variants):")
    print("=" * 80)
    
    # Get all nodes
    all_nodes = list(graph.nodes())
    
    for i, node_id in enumerate(sorted(all_nodes), 1):
        node_text = graph_builder.node_text.get(node_id, node_id)
        variants = graph_builder.node_variants.get(node_id, [])
        
        print(f"\n[{i}] Node ID: {node_id}")
        print(f"    Original text: {node_text}")
        print(f"    Case: {repr(node_text)}")  # Shows exact case
        
        if variants:
            print(f"    Variants ({len(variants)}):")
            for variant in variants:
                print(f"      - {variant} (case: {repr(variant)})")
        else:
            print(f"    Variants: None")
        
        # Show connections
        in_degree = graph.in_degree(node_id)
        out_degree = graph.out_degree(node_id)
        print(f"    Connections: {in_degree} incoming, {out_degree} outgoing")
    
    print("\n" + "=" * 80)
    print("Node Case Analysis:")
    print("=" * 80)
    
    # Analyze case patterns
    case_patterns = {
        "title_case": [],  # First letter uppercase
        "lowercase": [],
        "uppercase": [],
        "mixed_case": []
    }
    
    for node_id in all_nodes:
        node_text = graph_builder.node_text.get(node_id, node_id)
        if node_text:
            if node_text.islower():
                case_patterns["lowercase"].append(node_text)
            elif node_text.isupper():
                case_patterns["uppercase"].append(node_text)
            elif node_text.istitle() or (node_text[0].isupper() and node_text[1:].islower()):
                case_patterns["title_case"].append(node_text)
            else:
                case_patterns["mixed_case"].append(node_text)
    
    for pattern, nodes in case_patterns.items():
        if nodes:
            print(f"\n{pattern.replace('_', ' ').title()}: {len(nodes)} nodes")
            for node in nodes[:10]:  # Show first 10
                print(f"  - {node}")
            if len(nodes) > 10:
                print(f"  ... and {len(nodes) - 10} more")
    
    print("\n" + "=" * 80)
    print("Node Normalization Status:")
    print("=" * 80)
    print(f"Normalization enabled: {graph_builder.normalize_nodes}")
    print(f"Similarity threshold: 0.85 (for merging similar nodes)")
    
    if graph_builder.normalize_nodes:
        print("\nNote: Similar nodes (semantic similarity > 0.85) are merged.")
        print("Original variants are stored in node_variants dictionary.")
    else:
        print("\nNote: Node normalization is disabled. Each unique text becomes a separate node.")

def test_query_matching(pipeline, query):
    """Test how a query matches against nodes"""
    print("\n" + "=" * 80)
    print(f"Testing Query: '{query}'")
    print("=" * 80)
    
    retriever = pipeline.graph_retriever
    
    # Test with different thresholds
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    
    for threshold in thresholds:
        nodes = retriever.retrieve_nodes(query, top_k=10, threshold=threshold)
        print(f"\nThreshold {threshold}: Found {len(nodes)} nodes")
        if nodes:
            for node_id, score in nodes[:5]:
                node_text = retriever.node_text.get(node_id, node_id)
                print(f"  - {node_text} (score: {score:.3f})")

def main():
    # Sample documents
    documents = [
        "Climate change causes rising sea levels, which leads to coastal flooding.",
        "Deforestation reduces carbon capture, increasing atmospheric CO2.",
        "Higher CO2 levels accelerate global warming, exacerbating climate change.",
        "Coastal flooding damages infrastructure and causes population displacement.",
        "Climate policies aim to reduce emissions, thereby mitigating climate change effects."
    ]
    
    # Initialize and index
    print("Initializing pipeline...")
    pipeline = CausalRAGPipeline()
    
    print("Indexing documents...")
    pipeline.index(documents)
    
    # Save the index
    save_dir = "causalrag_index"
    print(f"\nSaving index to {save_dir}...")
    pipeline.save(save_dir)
    print(f"Index saved successfully!")
    
    # Inspect nodes
    inspect_graph_nodes(pipeline)
    
    # Test query matching
    test_query_matching(pipeline, "How does deforestation affect the environment?")
    test_query_matching(pipeline, "deforestation")
    test_query_matching(pipeline, "Deforestation")

if __name__ == "__main__":
    main()

