"""Colab launcher: install, clone this branch, run the whole pipeline in the foreground with a heartbeat, sync to Drive.
Run after mounting Drive. Set STEP = "partc" first to run only Part C (cross-validation). Re-running resumes (finished runs are reused)."""
import os, pathlib, shutil, subprocess, time

def sh(c):
    subprocess.run(c, shell=True, check=True)

STEP = globals().get('STEP', 'all')     # set STEP = 'partc' before exec() to run only Part C
sh("pip -q install braindecode==2.1.0 mne pyyaml scipy pandas joblib scikit-learn")
BRANCH = globals().get("BRANCH", "main")
sh(f"rm -rf /content/repo && git clone -q -b {BRANCH} https://github.com/tarubee19/CalmSync-Re-Sampling-Task /content/repo")
os.chdir("/content/repo/experiments/experiment-05-focus-spectrum-features")
D = pathlib.Path("/content/drive/MyDrive/exp5_results"); D.mkdir(exist_ok=True)
R = pathlib.Path("results"); R.mkdir(exist_ok=True)
if any(D.iterdir()):
    shutil.copytree(D, R, dirs_exist_ok=True)
if not pathlib.Path("/content/data_work/S001.npz").exists():       # fresh runtime: windows must be rebuilt
    for f in ["data_checks.json", "baseline_window_check.csv"]:
        (R / f).unlink(missing_ok=True)
env = dict(os.environ, PYTHONPATH="src")
p = subprocess.Popen(f"python -u -m focus_spec.run {STEP} --raw /content/data_raw --work /content/data_work --results results 2>&1 | tee -a results/exp5_log.txt",
                     shell=True, env=env, start_new_session=True)
while p.poll() is None:                                              # foreground heartbeat keeps the free runtime alive
    time.sleep(120)
    subprocess.run(["cp", "-r", "results/.", str(D)])
subprocess.run(["cp", "-r", "results/.", str(D)])
print("exit", p.returncode)
