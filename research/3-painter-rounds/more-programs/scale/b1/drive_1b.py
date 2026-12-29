"""
Then checks every pin again and runs score_1b.py run, once. Posts one line at the end (file, md5, filed word) or one line if it stops. It starts nothing else and kills nothing."""
import hashlib, os, re, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); W = 'TOOLS/prizes/BOARD'; GATE = 'TOOLS/mem_gate.py'; NEED = '9'
PINS, YES, STARTED, HOLD = f'{H}/PINS_1B.txt', (f'{H}/EXT_OK', f'{H}/EXT2_OK'), f'{H}/STARTED', f'{H}/HOLD'; END = time.mktime(time.strptime('2026-12-23 12:00', '%Y-%m-%d %H:%M'))
PAINTED = re.compile(r'^2026-12-2\d \d\d:\d\d:\d\d \[lab diverse\] -> the lead: PAINTING DONE, k 402400-403599,', re.M); QUEUED = re.compile(r'^\S*[Pp]ython\S* (?:-[A-Za-z]+ )*\S*mem_gate\.py .*--need'); GRACE = 900
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); now = lambda: time.strftime('%Y-%m-%d %H:%M:%S')
def log(m): print(now(), m, flush=True)
def say(m):
    with open(W, 'a') as h: h.write(f'{now()} [lab scale] -> the lead: {m}\n')
    log(m)
def die(m): say(f'1b STOPPED: {m}. No number is reported. Log {H}/logs/drive.log'); sys.exit(2)
def pins():
    bad = [f for h, f in (l.split(None, 1) for l in open(PINS).read().splitlines() if l.strip()) if not os.path.exists(f) or md5f(f) != h]; bad and die(f'a pinned file changed or is missing: {bad[0]}')
def yes(): h = md5f(PINS); return all(os.path.exists(f) and re.search(rf'^OK {h}\b', open(f).read(), re.M) for f in YES)          # a line that starts 'OK <md5 of PINS_1B.txt>'
def queued(): return any(QUEUED.match(c) for c in subprocess.run(['ps', '-axo', 'command='], capture_output=True, text=True).stdout.splitlines())
def painted(): return bool(PAINTED.search(open(W, errors='ignore').read()))
def wait(f, what):
    log(f'waiting: {what}')
    while not f(): time.time() > END and die(f'no {what} by 23 Dec 12:00'); time.sleep(60)
    log(f'seen: {what}')
def room():
    """nobody queued, no HOLD file, on three looks a minute apart; then one ask, without queueing"""
    for _ in range(3):
        if queued() or os.path.exists(HOLD): return False
        time.sleep(60)
    r = subprocess.run(['python3', '-I', GATE, '--need', NEED], capture_output=True, text=True); r.returncode and time.sleep(240); r.returncode == 0 and log(r.stdout.strip()); return r.returncode == 0
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 19 or sys.exit('nice 19')
    try: os.close(os.open(STARTED, os.O_CREAT | os.O_EXCL))
    except FileExistsError: sys.exit('already started')
    try:
        pins(); wait(yes, 'the yes files of the judge and the checker'); wait(painted, "the end of lab diverse's painting"); time.sleep(GRACE); wait(room, 'free memory with nobody queued'); pins(); yes() or die('a yes file was taken back')
        import json; go = lambda args, lg: subprocess.run([sys.executable, '-I', '-B', f'{H}/score_1b.py', *args], stdout=open(f'{H}/logs/{lg}', 'x'), stderr=subprocess.STDOUT, cwd=H, timeout=21600).returncode; T = f'{H}/PAINTTEST.json'          # the rehearsal first (draws outside the block, untrained nets), unless it has passed with this very code
        if not (os.path.exists(T) and (t := json.load(open(T)))['pass'] and t['code'] == md5f(f'{H}/score_1b.py')): r = go(['painttest', T], 'painttest_drive.log'); r and die(f'the rehearsal ended with code {r}, see {H}/logs/painttest_drive.log'); log('rehearsal passed'); wait(room, 'free memory again, for the run')
        r = go(['run'], 'run.log'); r and die(f'the scoring ended with code {r}, see {H}/logs/run.log')
        J = json.load(open(f'{H}/out/READ_1B.json')); say(f'RESULT 1b {H}/out/RESULT_1B.md {md5f(f"{H}/out/RESULT_1B.md")}. Filed word: {J["line"]}. Not yet checked by the checker.')
    except Exception as e: die(f'the waiting script failed: {type(e).__name__}: {e}')          # never silent
