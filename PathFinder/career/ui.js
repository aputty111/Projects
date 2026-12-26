const $=s=>document.querySelector(s),box=$('[type=checkbox]'),statusEl=$('#status')
async function api(path,data){
 const res=await fetch('/'+path,data?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}:{})
 if(!res.ok)throw Error('Could not complete request. Check input and retry.')
 return res.json()
}
function el(parent,tag,value,fn){
 const node=document.createElement(tag);node.textContent=value;parent.append(node)
 if(fn)node.onclick=fn
 return node
}
async function profile(remember){
 const p=await api('profile',remember===undefined?null:{remember})
 box.checked=p.remember;$('#facts').textContent=p.skills.join(', ')||'Try “I enjoy math and coding”'
}
box.onchange=()=>profile(box.checked)
$('#reset').onclick=async()=>{await profile(false);$('#log').replaceChildren()}
let busy=false
async function ask(question){
 if(busy)return
 busy=true;statusEl.textContent='Searching…'
 el($('#log'),'b',question)
 try{
 const r=await api('chat',{question,field:$('select').value,max_weeks:Number($('[type=number]').value)})
 const a=el($('#log'),'article',r.answer)
 r.sources.forEach((s,i)=>{
 const d=el(a,'details','');el(d,'summary','['+(i+1)+'] '+s.title+' · '+s.source)
 el(d,'small',s.evidence+' · '+s.date)
 for(const vote of [1,-1])el(d,'button',vote>0?'Helpful':'Unhelpful',async()=>{await api('feedback',{career:s.id,vote});d.querySelectorAll('button').forEach(b=>b.disabled=true)})
 })
 await profile();statusEl.textContent=''
 }catch(e){statusEl.textContent=e.message}finally{busy=false;$('form').scrollIntoView({block:'nearest'})}
}
$('form').onsubmit=e=>{e.preventDefault();const t=$('[type=text]');ask(t.value);t.value=''}
profile().then(async()=>{
 for(const q of ['I enjoy coding and math','Data analyst guide for averages','Projects within 3 weeks','ଡାଟା ବିଶ୍ଳେଷକ ପାଇଁ କେଉଁ ଦକ୍ଷତା ଦରକାର?'])el($('#examples'),'button',q,()=>ask(q))
 for(const title of await api('roles'))el($('#roles'),'button',title,()=>ask('What skills do I need as a '+title+'?'))
})
