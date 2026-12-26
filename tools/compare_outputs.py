import json, sys
a = [json.loads(l) for l in open(sys.argv[1])]
b = [json.loads(l) for l in open(sys.argv[2])]
for x, y in zip(a, b):
    print(x["index"], x["output_tokens"], y["output_tokens"], "IDENTICAL" if x["output"] == y["output"] else "DIFFERS")
