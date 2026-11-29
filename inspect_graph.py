import pickle
with open("data/processed/toronto.pkl", "rb") as f:  #load Toronto graph
    G = pickle.load(f)

print("=" * 50)
print("TORONTO ROAD NETWORK")
print("=" * 50)
print("Dataset name:", G.name)
print("Number of nodes:", G.n)
print("Number of directed arcs:", G.m)
print("Directed:", G.directed)
print("Coordinates available:", G.coords is not None)
print("\nFIRST 5 NODES")   #first 5 nodes
for node in range(5):
    print(f"Node {node}:")
    print("  Coordinates:", G.coords[node])
    print("  Connections:", G.adj[node][:5])

print("\nFIRST 5 EDGES")    #inspect first 5 edges
for u in range(5):
    for v, weight in G.adj[u][:2]:
        print(f"{u} -> {v}, distance = {weight}")

weights = [
    weight
    for neighbors in G.adj
    for _, weight in neighbors
]
print("\nEDGE WEIGHT STATISTICS")
print("Minimum:", min(weights))
print("Maximum:", max(weights))
print("Average:", sum(weights) / len(weights))

print("\nGraph summary:")
print(G.summary())
