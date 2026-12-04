const $ = id => document.getElementById(id);
const form = $("issue-form");
let initialized, page = 1, search = "", generation = 0, requestID = crypto.randomUUID();
async function api(path, body) {
  const r = await fetch("/api/"+path, body === undefined ? {cache:"no-store"} :
    {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const data = await r.json().catch(()=>({}));
  if (!r.ok) {
    if (r.status === 401 && !$("console").hidden) await start();
    throw Error(typeof data.detail === "string" ? data.detail : "请求失败，请核对填写内容");
  }
  return data;
}
function feedback(el,message,error=false) {el.textContent=message;el.classList.toggle("error",error);}
async function start() {
  const s=await api("session");
  $("boot").hidden=true; $("console").hidden=$("account").hidden=!s.authenticated;
  $("entry").hidden=s.authenticated; initialized=!s.setup;
  const auth=$("auth");
  $("code-field").hidden=$("setup-help").hidden=$("confirm-field").hidden=initialized;
  auth.elements.code.required=auth.elements.confirm.required=!initialized;
  auth.elements.password.minLength=initialized?1:12;
  auth.elements.password.autocomplete=initialized?"current-password":"new-password";
  $("entry-title").textContent=initialized?"管理员登录":"初始化签发管理员";
  $("auth-submit").textContent=initialized?"登录":"设置密码并进入";
  if (s.authenticated) await render();
}
$("auth").onsubmit=async e=>{
  e.preventDefault();const f=e.currentTarget,notice=f.querySelector(".notice");const password=f.elements.password.value;
  if (!initialized && password!==f.elements.confirm.value) return feedback(notice,"两次密码不一致",true);
  $("auth-submit").disabled=true;
  try {await api(initialized?"login":"setup",initialized?{password}:{password,code:f.elements.code.value});f.reset();feedback(notice,"");await start();}
  catch(err){feedback(notice,err.message,true);}finally{$("auth-submit").disabled=false;}
};
$("logout").onclick=async()=>{try{await api("logout",{});location.reload();}catch(e){alert(e.message);}};
async function render(){
  const history=location.hash==="#history";
  $("issue").hidden=history;$("history").hidden=!history;
  document.querySelectorAll("nav button").forEach(b=>b.setAttribute("aria-current",b.dataset.tab===(history?"history":"issue")?"page":"false"));
  if(history) await list();
}
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>location.hash=b.dataset.tab);
window.onhashchange=()=>{if(!$("console").hidden) void render();};
function preview(){
  $("preview-cards").textContent=form.elements.cards.value||"—";
  $("preview-customer").textContent=form.elements.customer.value.trim()||"—";
  $("preview-expiry").textContent=form.elements.expiry.value?form.elements.expiry.value+" 23:59:59":"—";
}
form.oninput=()=>{preview();requestID=crypto.randomUUID();feedback(form.querySelector(".notice"),"");};
function link(id){
  const a=document.createElement("a");a.href="/api/licenses/"+id+"/download";a.textContent="下载 License";a.download="toolchain-license-"+id+".json";return a;
}
form.onsubmit=async e=>{
  e.preventDefault();
  const btn=form.querySelector("button[type=submit]"),notice=form.querySelector(".notice");
  if(btn.disabled)return;
  const data=Object.fromEntries(new FormData(form)); data.cards=Number(data.cards);
  data.installation=data.installation.toLowerCase();data.request_id=requestID;btn.disabled=true;
  try{const result=await api("licenses",data);feedback(notice,"已签发，可在签发记录中再次下载。");notice.append(link(result.id));}
  catch(err){feedback(notice,err.message,true);}finally{btn.disabled=false;}
};
async function list(){
  const version=++generation;
  const rows=$("rows");feedback($("history-status"),"读取中…");
  try{
    const data=await api("licenses?"+new URLSearchParams({q:search,page}));
    if(version!==generation)return;
    rows.replaceChildren();feedback($("history-status"),data.items.length?"":"没有符合条件的签发记录。");
    for(const item of data.items){
      const tr=rows.insertRow(), who=tr.insertCell();who.textContent=item.customer;
      const id=document.createElement("small");id.className="mono";id.textContent=item.installation;who.append(id);
      for(const value of [item.cards,item.expiry,new Date(item.issued*1000).toLocaleString("zh-CN",{timeZone:"Asia/Shanghai",hour12:false})])tr.insertCell().textContent=value;
      tr.insertCell().append(link(item.id));
    }
    $("total").textContent=data.total+" 条记录 · 第 "+page+" 页";
    $("previous").disabled=page<=1;$("next").disabled=page*20>=data.total;
  }catch(e){if(version===generation)feedback($("history-status"),e.message,true);}
}
$("search").onsubmit=e=>{e.preventDefault();page=1;search=e.currentTarget.querySelector("input").value.trim();void list();};
$("previous").onclick=()=>{if(page>1){page--;void list();}};$("next").onclick=()=>{page++;void list();};
start().catch(e=>feedback($("boot"),e.message,true));
