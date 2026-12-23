"""Colab launcher for Experiment 6: install, clone this branch, run the pipeline in the foreground with a heartbeat, sync to Drive.
Run after mounting Drive. Re-running resumes (finished training runs and the cross-rate table are reused)."""
import os, pathlib, shutil, subprocess, time

def sh(c):
    subprocess.run(c, shell=True, check=True)

STEP = globals().get("STEP", "all")
BRANCH = globals().get("BRANCH", "experiment-06-formula-two-stage")
sh("pip -q install braindecode==2.1.0 mne pyyaml scipy pandas joblib scikit-learn tabulate")
sh(f"rm -rf /content/repo && git clone -q -b {BRANCH} https://github.com/tarubee19/CalmSync-Re-Sampling-Task /content/repo")
os.chdir("/content/repo/experiments/experiment-06-focus-formula-two-stage")
D = pathlib.Path("/content/drive/MyDrive/exp6_results"); D.mkdir(exist_ok=True)
R = pathlib.Path("results"); R.mkdir(exist_ok=True)
if any(D.iterdir()):
    shutil.copytree(D, R, dirs_exist_ok=True)
if not pathlib.Path("/content/data_work/S001.npz").exists():       # fresh runtime: windows must be rebuilt
    for f in ["data_checks.json", "baseline_window_check.csv"]:
        (R / f).unlink(missing_ok=True)
env = dict(os.environ, PYTHONPATH="src")
p = subprocess.Popen(f"python -u -m focus_f6.run {STEP} --raw /content/data_raw --work /content/data_work --results results 2>&1 | tee -a results/exp6_log.txt",
                     shell=True, env=env, start_new_session=True)
while p.poll() is None:                                              # foreground heartbeat keeps the free runtime alive
    time.sleep(120)
    subprocess.run(["cp", "-r", "results/.", str(D)])
subprocess.run(["cp", "-r", "results/.", str(D)])
print("exit", p.returncode)
