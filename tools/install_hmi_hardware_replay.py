"""Step 10B: build a separate TouchGFX PC replay project from an STM32 RAM capture."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import shutil
import struct
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COUNT, WIDTH, META_BYTES = 50, 512, 48
EXPECTED_META = (0x41434239, 50, 50, 25000000, 1000, 100, 50, 1, 50, 0, 0, 50)

def require(condition, message):
    if not condition:
        raise ValueError(message)

def integer(v, name, lo, hi):
    require(type(v) is int and lo <= v <= hi, f"Invalid {name}: {v!r}")
    return v

def decode(raw):
    require(len(raw) == META_BYTES + COUNT * WIDTH, "Expected a 25648-byte AC_BENCH capture")
    meta = struct.unpack_from("<12I", raw)
    require(meta == EXPECTED_META, f"Capture metadata does not match the completed 50% INT8 demonstration: {meta}")
    rows, lines = [], []
    for i in range(COUNT):
        frame = raw[META_BYTES + i*WIDTH:META_BYTES + (i+1)*WIDTH]
        require(b"\0" in frame, f"Sample {i+1}: unterminated frame")
        line = frame.split(b"\0", 1)[0].rstrip(b"\r\n")
        r = json.loads(line.decode("ascii"))
        require(isinstance(r, dict), f"Sample {i+1}: invalid record")
        require(r.get("v") == 1 and r.get("type") == "result" and r.get("run") == "R01", f"Sample {i+1}: protocol/run mismatch")
        require(type(r.get("seq")) is int and r["seq"] == i+1 and type(r.get("sample_index")) is int and r["sample_index"] == i, f"Sample {i+1}: sequence mismatch")
        require(r.get("model") == "int8", f"Sample {i+1}: wrong model")
        require(r.get("valid") is True and r.get("mock") is False, f"Sample {i+1}: not valid real inference")
        require(type(r.get("dropped")) is int and r["dropped"] == 0, f"Sample {i+1}: telemetry drop")
        require(r.get("class") in ("normal", "anomaly"), f"Sample {i+1}: unknown class")
        score = r.get("score")
        require(type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1, f"Sample {i+1}: invalid score")
        infer = integer(r.get("infer_us"), "inference time", 0, 0xFFFFFFFF)
        response = integer(r.get("response_us"), "response time", infer, 0xFFFFFFFF)
        require(type(r.get("deadline_us")) is int and r["deadline_us"] == meta[5]*1000, f"Sample {i+1}: wrong deadline")
        require(type(r.get("miss")) is bool and r["miss"] == (response > r["deadline_us"]), f"Sample {i+1}: wrong deadline flag")
        cpu = r.get("cpu_pct")
        if cpu is not None:
            integer(cpu, "CPU load", 0, 100)
        rows.append(r)
        lines.append(line + b"\n")
    return meta, rows, lines

def header(meta, rows):
    max_infer = max(r["infer_us"] for r in rows)
    # Axis maximum in ms, rounded up to convenient 20 ms groups with headroom.
    graph_max = max(20, ((max_infer*11 + 200000 - 1)//200000)*20)
    s = ["#ifndef ACOUSTIC_HARDWARE_REPLAY_DATA_HPP",
         "#define ACOUSTIC_HARDWARE_REPLAY_DATA_HPP",
         "// Generated from validated STM32 capture bytes. Never synthetic telemetry.",
         "namespace acoustic { namespace replay {",
         f"constexpr unsigned LoadPct = {meta[2]}u;",
         f"constexpr unsigned PeriodMs = {meta[4]}u;",
         f"constexpr unsigned DeadlineMs = {meta[5]}u;",
         f"constexpr unsigned Count = {len(rows)}u;",
         f"constexpr unsigned GraphMaxMs = {graph_max}u;",
         f"constexpr int GraphIntervalMs = {max(5,graph_max//3)}u;",
         "struct Row { unsigned seq, inferUs, responseUs, deadlineUs, cpuPct; bool cpuAvailable; float score; bool anomaly, miss; };",
         "constexpr Row Rows[Count] = {"]
    for r in rows:
        cpu = r.get("cpu_pct")
        def b(v): return "true" if v else "false"
        s.append("    {%du, %du, %du, %du, %du, %s, %.9ff, %s, %s}," % (
            r["seq"], r["infer_us"], r["response_us"], r["deadline_us"],
            0 if cpu is None else cpu, b(cpu is not None), r["score"],
            b(r["class"]=="anomaly"), b(r["miss"])))
    return "\n".join(s+["};", "} }", "#endif", ""])

def once(s, old, new, name):
    require(s.count(old)==1, f"{name}: expected one exact source anchor: {old[:80]}")
    return s.replace(old,new,1)

def engine_patch(s):
    name="SimulationEngine.hpp"
    s=once(s,"#include <array>","#include <gui/model/HardwareReplayData.hpp>\n#include <array>",name)
    s=once(s,"unsigned loadPct = 25;","unsigned loadPct = replay::LoadPct;",name)
    s=once(s,"unsigned deadlineMs = 100;","unsigned deadlineMs = replay::DeadlineMs;",name)
    s=once(s,"unsigned samples = 50;","unsigned samples = replay::Count;",name)
    s=once(s,"unsigned cpuPct = 0;","unsigned cpuPct = 0;\n    bool cpuAvailable = true;",name)
    s=once(s,"PeriodMs = 1000","PeriodMs = replay::PeriodMs",name)
    start=s.index("    bool configure(const Config& c) {")
    end=s.index("    bool start()",start)
    s=s[:start]+"    // Captured configuration is immutable; controls cannot change the board.\n    bool configure(const Config&) { return false; }\n"+s[end:]
    start=s.index("        Sample s;\n",s.index("    void generate()"))
    end=s.index("        latest_ = s;",start)
    s=s[:start]+"""        const replay::Row& r = replay::Rows[processed_];
        Sample s;
        s.seq = r.seq;
        s.precision = config_.precision;
        s.loadPct = config_.loadPct;
        s.cpuPct = r.cpuPct;
        s.cpuAvailable = r.cpuAvailable;
        s.score = r.score;
        s.anomaly = r.anomaly;
        s.inferUs = r.inferUs;
        s.responseUs = r.responseUs;
        s.deadlineUs = r.deadlineUs;
        s.miss = r.miss;
"""+s[end:]
    s=s.replace("Synthetic samples are emitted at one-second boundaries","Captured samples are replayed at one-second simulator boundaries")
    return s

def view_patch(s, name):
    if name in ("OverviewView.cpp","RealtimeView.cpp"):
        s=once(s,'        format(cpuValue, cpuValueBuffer, "%u%c", s.cpuPct, \'%\');',
               '        if (s.cpuAvailable) format(cpuValue, cpuValueBuffer, "%u%c", s.cpuPct, \'%\');\n        else text(cpuValue, cpuValueBuffer, "--");',name)
    if name=="RealtimeView.cpp":
        s=once(s,"    RealtimeViewBase::setupScreen();","""    RealtimeViewBase::setupScreen();
    inferenceGraph.setGraphRangeY(0, acoustic::replay::GraphMaxMs);
    inferenceGraphMajorYAxisGrid.setInterval(acoustic::replay::GraphIntervalMs);
    inferenceGraphMajorYAxisLabel.setInterval(acoustic::replay::GraphIntervalMs);""",name)
        s=once(s,"        cpuGraph.addDataPoint(static_cast<float>(point.cpuPct));",
               "        if (point.cpuAvailable) cpuGraph.addDataPoint(static_cast<float>(point.cpuPct));",name)
    if name=="ControlView.cpp":
        for button in ("FP32","INT8","Load0","Load25","Load50","Load75","DeadlineMinus","DeadlinePlus","SamplesMinus","SamplesPlus"):
            s=once(s,f"btn{button}.setTouchable(!running);",f"btn{button}.setTouchable(false);",name)
    return s

LABELS = {
    "SIMULATION MODE": "HW REPLAY",
    "MOCK DATA": "RECORDED DATA",
    "SIMULATED CONTROL": "PLAYBACK CONTROL",
    "START EXPERIMENT": "START REPLAY",
    "STOP": "STOP REPLAY",
    "Model selection: simulation only": "Captured settings are fixed",
    "Experiment Configuration": "Captured Configuration",
    "Experiment Status": "Replay Status",
    "Samples processed": "Samples displayed",
    "Real-Time Monitoring": "Recorded Timing",
    "CPU Utilization History (%)": "CPU history (valid samples)",
    "Period: 1000 ms": "Replay: 1000 ms",
    "Anomaly score over time (%)": "Recorded anomaly score (%)",
}
def text_patch(s):
    for old,new in LABELS.items():
        token=f">{old}</Translation>"
        if old=="SIMULATION MODE":
            require(s.count(token)==4, "Expected four SIMULATION MODE labels; check project version")
        elif old in ("MOCK DATA","START EXPERIMENT","Model selection: simulation only"):
            require(token in s, f"Missing expected text: {old}")
        s=s.replace(token,f">{new}</Translation>")
    return s

def plan_patches(src, meta, rows):
    m=Path("gui/include/gui/model")
    key=m/"SimulationEngine.hpp"
    patches={key:engine_patch((src/key).read_text(encoding="utf-8-sig")),
             m/"HardwareReplayData.hpp":header(meta,rows)}
    for screen,name in [("overview","OverviewView.cpp"),("realtime","RealtimeView.cpp"),("control","ControlView.cpp")]:
        p=Path("gui/src")/(screen+"_screen")/name
        patches[p]=view_patch((src/p).read_text(encoding="utf-8-sig"),name)
    p=Path("assets/texts/texts.xml")
    patches[p]=text_patch((src/p).read_text(encoding="utf-8-sig"))
    return patches

def install(source, capture, output):
    source, capture, output = source.resolve(), capture.resolve(), output.resolve()
    require(source.is_dir(),f"HMI project not found: {source}")
    require(not output.exists(),f"Output already exists; choose a new directory to preserve it: {output}")
    require(source != output and source not in output.parents,"Output must be outside the original HMI project")
    require(any(source.glob("*.touchgfx")),"No TouchGFX Designer project found in source")
    raw=capture.read_bytes()
    meta, rows, lines=decode(raw)
    patches=plan_patches(source,meta,rows)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".hmi_replay_",dir=output.parent) as t:
        dst=Path(t)/output.name
        shutil.copytree(source,dst,ignore=lambda directory,names: shutil.ignore_patterns(".vs","*.user","backup","*.bak")(directory,names) | ({"build"} if Path(directory).resolve() == source else set()))
        for p,s in patches.items():
            (dst/p).write_text(s,encoding="utf-8",newline="\n")
        evidence=dst/"replay_evidence"
        evidence.mkdir(exist_ok=False)
        (evidence/"capture.ndjson").write_bytes(b"".join(lines))
        summary={
            "mode":"recorded hardware telemetry replay; not continuous live monitoring",
            "capture_sha256":hashlib.sha256(raw).hexdigest(),
            "capture_bytes":len(raw),"metadata":list(meta),"model":"int8","load_pct":meta[2],
            "clock_hz":meta[3],"period_ms":meta[4],"deadline_ms":meta[5],
            "valid_records":len(rows),"missing_cpu":sum(r.get("cpu_pct") is None for r in rows),
            "misses":sum(r["miss"] for r in rows),"mock":False,
            "note":"CPU null/missing shown as -- and skipped in CPU history. History x-axis is available-sample index.",
        }
        (evidence/"replay_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
        dst.rename(output)
    print(f"REPLAY INSTALL PASS | {len(rows)}/50 genuine hardware records")
    print(f"INT8 | 50% configured workload | 100 ms deadline | misses {summary['misses']}")
    print(f"CPU unavailable: {summary['missing_cpu']} | capture SHA256: {summary['capture_sha256']}")
    for f in output.glob("*.touchgfx"):
        print("OPEN TOUCHGFX:",f)
    print("Original HMI source, firmware and official benchmark results were not modified.")

def fixture():
    # Synthetic test bytes ONLY. Never used by install or saved to the HMI.
    data=[]
    for i in range(COUNT):
        row=dict(v=1,type="result",run="R01",seq=i+1,sample_index=i,model="int8",
                 score=0.5, infer_us=42000,response_us=42100,deadline_us=100000,
                 miss=False,valid=True,mock=False,dropped=0,cpu_pct=None if i==0 else 53)
        row["class"]="normal"
        data.append(row)
    return data

def pack(rows, meta=EXPECTED_META):
    return struct.pack("<12I",*meta)+b"".join(json.dumps(r).encode().ljust(WIDTH,b"\0") for r in rows)

def selftest():
    rows=fixture(); raw=pack(rows)
    meta, result, lines=decode(raw)
    assert len(result)==50 and len(lines)==50
    assert result[0]["cpu_pct"] is None
    assert "42000u, 42100u, 100000u, 0u, false" in header(meta,result)
    tests=3
    cases=[("mock",True),("valid",False),("seq",6),("model","fp32"),("dropped",1),("cpu_pct",101),
           ("miss",True),("response_us",1),("score",1.1),("sample_index",19)]
    for k,v in cases:
        bad=fixture(); bad[0][k]=v
        try: decode(pack(bad))
        except ValueError: tests+=1
        else: raise AssertionError(f"Accepted invalid {k}")
    for bad in (raw[:-1],pack(rows,EXPECTED_META[:2]+(25,)+EXPECTED_META[3:])):
        try: decode(bad)
        except ValueError:tests+=1
        else:raise AssertionError("Accepted invalid capture")
    print(f"Replay parser self-tests PASS | {tests}/{tests} (synthetic test inputs only)")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--capture",type=Path)
    p.add_argument("--source",type=Path,default=ROOT/"hmi/AcousticSense_RT_HMI")
    p.add_argument("--output",type=Path,default=ROOT/"workspace/hmi_replay/AcousticSense_RT_HMI")
    a=p.parse_args()
    if a.self_test:selftest();return
    require(a.capture is not None,"Specify --capture or --self-test")
    install(a.source,a.capture,a.output)

if __name__=="__main__":
    try:main()
    except (ValueError, OSError, KeyError, TypeError) as e:raise SystemExit("ERROR: "+str(e))
