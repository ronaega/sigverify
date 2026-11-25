import json

with open(r"C:\Users\ronae\.gemini\antigravity\brain\ec3c27da-50dd-4643-9aad-c9ddad597cb8\.system_generated\logs\transcript.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if "scratch_crop2_non_stamp.png" in line:
            data = json.loads(line)
            print("Step", data.get("step_index"))
            for tc in data.get("tool_calls", []):
                print(tc.get("args", {}).get("CommandLine", ""))
