"""Exercise the local HTML report in headless Chrome without network dependencies."""
import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

PROBE="""
<script>
(()=>{
try{
 let methods=0,prefixes=0;
 const check=(ok,msg)=>{if(!ok)throw new Error(msg+' '+methods+' '+prefixes)};
 const set=(id,val)=>{el(id).value=val;el(id).dispatchEvent(new Event('change'))};
 const S=[...new Set(data.summary.map(v=>v.p))];
 for (const ds of ['X','Edge'])for(const p of S)for(const k of [5,8]){
   set('ds',ds);set('scale',p);set('budget',k);
   const q=z=>z.ds===ds&&z.p===p&&z.k===k;
   for (const name of data.order){
     set('method',name);
     const z=data.summary.find(t=>q(t)&&t.method===name);
     check(el('cards').querySelector('strong').textContent===num(z.f1,4),'macro F1');
     check(el('methodBox').querySelector('tr.active').cells[0].textContent===name,'method');
     check(el('foldBox').querySelectorAll('tbody tr').length===z.n,'fold count');
     check(el('classes').querySelectorAll('tbody tr').length===(ds==='X'?19:15),'class count');
     methods++;
   }
   set('method','G1');
   for(const t of data.rank.filter(q)){
     set('case',id(t));
     let row=el('foldBox').querySelector('tr.active');
     check(row.cells[2].textContent===t.G1&&row.cells[3].textContent===t.joint,'fields');
     const a=data.groups.find(exact);
     check(a.accepted+a.rejected+a.no_valid+a.indivisible+a.no_axis===a.old_no_split,'stops');
     check(el('caseNote').textContent.includes(String(t.new_leaves)+' 叶'),'leaves');
     check(el('prefix').textContent.endsWith(t.prefix.split('|').join(' · ')),'prefix');
     const w=data.cand.find(x=>exact(x)&&x.field===t.G1);
     check(w.G1_rank===1,'rank');
     check(el('candidates').querySelector('tbody tr').cells[2].textContent.includes(num(w.G1,4)),'top');
     prefixes++;
   }
 }
 el('edge1').click();check(val('scale')==='1'&&val('method')==='G1','edge1');
 el('edge3').click();check(val('scale')==='3'&&val('budget')==='8','edge3');
 el('more').click();check(el('methodBox').querySelectorAll('tbody tr').length===21,'all settings');
 el('methodBox').querySelector('[data-method="KM1_guard"]').click();check(val('method')==='KM1_guard','pick');
 el('foldBox').querySelector('button').click();
 for(const by of ['GB','G1','joint','GB_guard','G1_guard']){set('sort',by);check(el('candidates').querySelector('tbody tr td.highlight'),'sort')}
 document.body.setAttribute('data-verified',methods+'-'+prefixes);
}catch(e){document.body.setAttribute('data-verified','error '+e.message+' '+String(e.stack).slice(0,190))}
})();
</script>
"""


def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--chrome',type=Path,default=Path('C:/Program Files/Google/Chrome/Application/chrome.exe'))
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        dest=Path(tmp)
        test=dest/'probe.html'
        page=(args.folder/'explore.html').read_text(encoding='utf8')
        test.write_text(page.replace('</body>',PROBE+'</body>'),encoding='utf8')
        res=subprocess.run([str(args.chrome),'--headless','--disable-background-networking','--disable-sync',
            '--no-first-run','--no-default-browser-check','--disable-extensions','--disable-gpu',
            '--user-data-dir='+str(dest/'profile'),'--dump-dom',test.as_uri()],
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=140)
        m=re.search('data-verified="([^"]+)"',res.stdout.decode('utf8',errors='replace'))
        value=m.group(1) if m else None
        assert value==('168-8' if args.smoke else '420-300'),(value,res.stderr[-280:])
        print('All filter states and fold layouts verified:',value)


if __name__=='__main__':
    main()

