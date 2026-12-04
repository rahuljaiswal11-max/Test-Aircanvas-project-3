landmarks = {
    0: "Wrist",
    1: "Thumb CMC",
    2: "Thumb MCP",
    3: "Thumb IP",
    4: "Thumb TIP",
    5: "Index MCP",
    6: "Index PIP",
    7: "Index DIP",
    8: "Index TIP",
    9: "Middle MCP",
    10: "Middle PIP",
    11: "Middle DIP",
    12: "Middle TIP",
    13: "Ring MCP",
    14: "Ring PIP",
    15: "Ring DIP",
    16: "Ring TIP",
    17: "Pinky MCP",
    18: "Pinky PIP",
    19: "Pinky DIP",
    20: "Pinky TIP"
}

features = [
    "y12", "y8", "y11", "y7",
    "y16", "y6", "y15", "y10"
]

print("\nSHIFTED LANDMARK IDENTIFICATION")
print("--------------------------------")

for feature in features:

    index = int(feature[1:])

    print(
        feature,
        "->",
        landmarks[index]
    )