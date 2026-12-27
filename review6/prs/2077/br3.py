"""The real editor in Chromium: a feed with nitrate, its model changed by hand."""
import sys,os,re,time,subprocess,tempfile,pathlib,shutil,signal
T=sys.argv[1]; S="/tmp/claude-0/s/258095737608/scratchpad"; R=f"{S}/pr/{T}"; sys.path.insert(0,S+"/r6/prs/lib2")
from playwright.sync_api import sync_playwright
import yaml
d=pathlib.Path(tempfile.mkdtemp(dir=S+"/r6/prs/2077")); C=dict(volume=500.,conditions={"T":293.15})
sp={"format":2,"name":"p","options":{"time_unit":"d"},"models":{"asm1":{"source":"shipped"}},"units":{"feed":{"kind":"influent","model":"asm1","Q":1000.,"composition":{"SS":100.,"SNO":3.,"SALK":7.}},"tank":dict(kind="cstr",model="asm1",**C),"clar":dict(kind="ideal_clarifier",model="asm1",underflow_Q=100.,particulate_species=["XI","XB_H"])},"connections":["feed.out -> tank.inlet","tank.out -> clar.inlet"]}
f=d/"flowsheet.yaml"; f.write_text(yaml.safe_dump(sp,sort_keys=False))
env={**os.environ,"PYTHONPATH":R,"PYTHONDONTWRITEBYTECODE":"1","AQUAKIN_UI_CONFIG":str(d/"ui.json")}
pr=subprocess.Popen([sys.executable,"-m","aquakin_ui",str(f),"--no-browser","--port","0"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,cwd=str(d),start_new_session=True)
def st(k): return pg.evaluate(f"()=>window.trame.state.get('{k}')")
def wait(js,ms=60000): pg.wait_for_function(js,timeout=ms)
def t(l,fn):
    try: print("*",l,fn(),flush=True)
    except Exception as e: print("*",l,type(e).__name__,str(e)[:300].replace("\n"," "),flush=True); pg.screenshot(path=str(d.parent/f"fail_{T}.png"))
def sel(u): pg.locator(f'.vue-flow__node[data-id="{u}"]').click(); pg.wait_for_timeout(500); u_=pg.get_by_role("tab",name="Unit"); u_.click() if u_.count() else None
def model(m,u="feed"):
    sel(u); pg.get_by_label("model",exact=False).first.locator("xpath=ancestor::div[contains(@class, 'v-field')][1]").click(); pg.locator(".v-overlay--active .v-list-item-title").get_by_text(m,exact=True).first.click(); return time.time()
def spec():
    pg.get_by_role("tab",name="Spec").click(); pg.wait_for_timeout(1500); x=pg.locator("#app pre").first.inner_text(); return x
D="window.trame.state.get('kept_names_open')"
def idle(): wait("()=>window.trame.state.get('checked') && !window.trame.state.get('checking') && !window.trame.state.get('busy')",90000)
try:
    for line in pr.stdout:
        m=re.search(r"aquakin is at (http://\S+)",line)
        if m: break
    with sync_playwright() as p:
        b=p.chromium.launch(executable_path="/opt/pw-browsers/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell",args=["--no-sandbox"]); pg=b.new_page(viewport={"width":1400,"height":900}); pg.goto(m.group(1)); pg.wait_for_selector(".vue-flow__node",timeout=60000); idle(); s0=spec()
        pg.set_default_timeout(12000)
        if T=="knbase":
            def one(): t0=model("asmn_n2o"); wait("()=>JSON.stringify(window.trame.state.get('sel_rows')).includes('SNH2OH')"); return f"model change shown after {time.time()-t0:.1f}s"
            t("base",one); sys.exit()
        def first(): t0=model("asmn_n2o"); wait("()=>JSON.stringify(window.trame.state.get('sel_rows')).includes('SNH2OH')"); a=time.time()-t0; wait(f"()=>{D}"); c=time.time()-t0; pg.wait_for_timeout(500); pg.screenshot(path=str(d.parent/"dialog.png")); return f"form after {a:.1f}s, dialog after {c:.1f}s:",pg.locator(".v-dialog .v-card").inner_text().replace("\n"," | ")
        w=subprocess.run(["pgrep","-P",str(pr.pid)],capture_output=True,text=True).stdout.split(); print("worker",w,[open(f"/proc/{k}/cmdline").read().replace(chr(0)," ")[:80] for k in w])
        def sig(x): [os.kill(int(k),x) for k in w]
        def allundo():
            pg.keyboard.press("Escape"); pg.wait_for_timeout(300)
            for _ in range(8):
                if not st("can_undo"): break
                pg.get_by_title("Undo the last edit of the flowsheet").click(); pg.wait_for_timeout(400)
            idle()
            if st("kept_names_open"): print("   dialog open although everything is undone:",[x["name"] for x in st("kept_names")]); pg.keyboard.press("Escape"); pg.wait_for_timeout(400)
            return spec()==s0
        first(); allundo()
        def apply_q(v): sel("clar"); g=pg.get_by_label(re.compile("nderflow")).first; g.fill(v); pg.get_by_role("button",name="Apply changes").click(); pg.wait_for_timeout(500)
        def late():
            sig(signal.SIGSTOP); model("asmn_n2o"); pg.wait_for_timeout(1500); x="busy",st("busy"),"open",st("kept_names_open"),"Save disabled",pg.get_by_role("button",name="Save",exact=True).is_disabled(); apply_q("250"); sig(signal.SIGCONT); wait(f"()=>{D}",60000); pg.wait_for_timeout(500); y=re.findall(r"model: \w+|underflow_Q: \S+",pg.evaluate("()=>''") or ""); pg.get_by_role("button",name="Undo the change of model").click(); pg.wait_for_timeout(1500); z=re.findall(r"model: \w+|underflow_Q: \S+",spec()); return x,"after the button:",z
        #t("slow worker, another edit applied, then the button",late)
        def two():
            apply_q("250"); sig(signal.SIGSTOP); model("asmn_n2o"); pg.wait_for_timeout(500); pg.get_by_title("Undo the last edit of the flowsheet").click(); pg.wait_for_timeout(500); sig(signal.SIGCONT); wait(f"()=>{D}",60000); pg.get_by_role("button",name="Undo the change of model").click(); pg.wait_for_timeout(1500); return re.findall(r"model: \w+|underflow_Q: \S+",spec())
        #t("Q=250 applied, model changed, undone, late dialog, the button",two); print("clean",allundo())
        def out(): model("asmn_n2o"); wait(f"()=>{D}"); pg.wait_for_timeout(400); pg.mouse.click(5,450); pg.wait_for_timeout(600); return "click outside: open",st("kept_names_open")

        def whole():
            model("asmn_n2o","tank"); pg.wait_for_timeout(1500); a=st("kept_names_open"); print("   tank alone: open",a,st("kept_names"),st("selected"),st("confirm_open"),st("confirm_lines"),[r for r in st("sel_rows") if r["key"]=="model"][0].get("value")); pg.screenshot(path="/tmp/claude-0/s/258095737608/scratchpad/r6/prs/2077/tank.png"); q=[x.inner_text() for x in pg.locator("button").all() if x.is_visible()][-6:]; pg.get_by_role("button",name=re.compile("Use asmn_n2o for")).first.click(); wait(f"()=>{D}",15000); pg.wait_for_timeout(400); return "tank alone opens",a,"buttons",q,[(k["name"],k["used"]) for k in st("kept_names")]
        t("whole plant",whole); print("clean",allundo())
        def dead(): sig(signal.SIGKILL); model("asmn_n2o"); pg.wait_for_timeout(9000); return "message",st("message"),"open",st("kept_names_open"),"busy",st("busy")
        t("worker killed",dead)
        sys.stdout.flush()
        b.close()
finally:
    os.killpg(pr.pid,signal.SIGTERM); time.sleep(1); shutil.rmtree(d,ignore_errors=True)
