const $=s=>document.querySelector(s);
const el=(tag,text,cls)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n};
const button=(label,fn)=>{const b=el('button',label);b.type='button';b.onclick=()=>Promise.resolve().then(fn).catch(error=>message(error.message));return b};
const modes={image:['이미지','이미지 생성','KREA 2 TURBO','이미지 생성하기','▧'],image_h3:['이미지','이미지 생성','MINIMAX H3 IMAGE','이미지 생성하기','▧'],edit:['편집','이미지 편집','KREA 2 EDIT','편집하기','✎'],video:['영상','영상 생성','MINIMAX H3 · POV','영상 생성하기','▷'],extend:['이어가기','영상 이어가기','MINIMAX H3 · CONTINUE','이어 만들기','⇢'],tools:['기타 툴','Face Fix','PIXELAI · H3 FACE FIX','얼굴 고치기','⚙'],writer:['Writer','프롬프트 작성','H3 PROMPT WRITER','프롬프트 작성하기','✍']};
const toolsConfigKey=()=>'face_fix';
const projectStorageKey='frame-phone-project';
let activeProject=null, projectList=[];
const isImageMode=k=>k==='image'||k==='image_h3';
function applyProjectOutputPrefix(graph){
  if(!activeProject?.id)return;
  const base='FrameStudio/Projects/'+activeProject.id;
  for(const node of Object.values(graph||{})){
    const prefix=node?.inputs?.filename_prefix;
    if(typeof prefix!=='string'||!prefix.trim())continue;
    const leaf=prefix.replaceAll('\\','/').split('/').filter(Boolean).pop()||'out';
    node.inputs.filename_prefix=base+'/'+leaf;
  }
}
async function refreshProjects(){
  const data=await api('/mobile/projects',{cache:'no-store'});
  projectList=Array.isArray(data?.projects)?data.projects:[];
  activeProject=projectList.find(p=>p.id===data?.active)||null;
  try{
    if(activeProject)localStorage.setItem(projectStorageKey,activeProject.id);
    else localStorage.removeItem(projectStorageKey);
  }catch{}
  return data;
}
function projectControls(parent){
  const box=el('section',undefined,'project-panel');
  box.append(el('strong','프로젝트'));
  box.append(el('p','선택한 프로젝트 폴더에 이미지·영상 결과가 모이고, 파일 선택에서 바로 고를 수 있습니다.','hint'));
  const current=activeProject?activeProject.name:'없음';
  const status=el('p','현재 · '+current,'hint');status.setAttribute('role','status');box.append(status);
  const items=[['','프로젝트 없음'],...projectList.map(p=>[p.id,p.name])];
  const pick=field(box,'projectId','프로젝트 선택','select',{items,refresh:false});
  pick.value=activeProject?.id||'';
  pick.onchange=async()=>{
    pick.disabled=true;
    try{
      await post('/mobile/projects/select',{id:pick.value||null});
      await refreshProjects();
      if(mode==='tools')draw();
      message(activeProject?'프로젝트 «'+activeProject.name+'» 을(를) 켰습니다.':'프로젝트를 끄고 기본 저장 위치를 씁니다.');
    }catch(err){message(err.message||String(err));pick.value=activeProject?.id||''}
    finally{pick.disabled=false}
  };
  const createRow=el('div',undefined,'pair');
  const nameInput=el('input');nameInput.type='text';nameInput.placeholder='새 프로젝트 이름';nameInput.maxLength=80;
  const create=button('만들기',async()=>{
    const name=nameInput.value.trim();
    if(!name){message('프로젝트 이름을 입력하세요.');return}
    create.disabled=true;
    try{
      await post('/mobile/projects',{name});
      await refreshProjects();
      nameInput.value='';
      if(mode==='tools')draw();
      message('프로젝트 «'+(activeProject?.name||name)+'» 을(를) 만들고 선택했습니다.');
    }catch(err){message(err.message||String(err))}
    finally{create.disabled=false}
  });
  createRow.append(nameInput,create);box.append(createRow);
  if(activeProject){
    const actions=el('div',undefined,'actions');
    actions.append(
      button('프로젝트 사진',()=>library(null,'image','프로젝트 사진',true,{projectRoot:'project:'+activeProject.id})),
      button('프로젝트 영상',()=>library(null,'video','프로젝트 영상',true,{projectRoot:'project:'+activeProject.id})),
    );
    box.append(actions);
    box.append(el('p','저장 위치 · output/'+(activeProject.path||('FrameStudio/Projects/'+activeProject.id)),'hint'));
  }
  parent.append(box);
}
const imageNavMode=k=>isImageMode(k)?'image':k;
const EDIT_ENGINES={
  krea2:{config:'edit',label:'KREA 2 EDIT',save:'14',vram:'Krea 2 편집'},
  qwen:{config:'edit_qwen',label:'QWEN 2.1 EDIT',save:'8',vram:'Qwen 편집'},
  h3:{config:'edit_h3',label:'MINIMAX H3 EDIT',save:'9',vram:'H3 편집'},
};
const editEngine=()=>EDIT_ENGINES[stored.editEngine]?stored.editEngine:'krea2';
const editConfigKey=()=>EDIT_ENGINES[editEngine()].config;
const H3_SHEET_PROMPT='A single finished photograph of the person shown in <Picture 1> in a real location. Preserve facial identity from the face close-up on the sheet and clothing from the full-body views. Discard the character-sheet layout, grey studio backdrop and demonstration poses. One camera view, natural light.';
const editLoras={'1.2':{identity:'krea2_identity_edit_v1_2_r128.safetensors'},'2.0':{identity:'krea2_identity_edit_v2.safetensors',general:'krea2_general_edit_v2.safetensors'}};
const editPositions=[['aligned (trained)','aligned · 출력에 고정'],['beside (right of target)','beside · 옆에 배치'],['bag of features','bag of features · 실험']];
function editTask(d){return d.version==='2.0'&&d.task==='general'?'general':'identity'}
function editGuideDefaults(d){
  const general=editTask(d)==='general';
  return {ref_boost:general?4:d.version==='2.0'?2:4,ref_boost_a:1,grounding_px:768,fit_mode:'fit',
    steps:d.recipe==='raw'?20:10,cfg:d.recipe==='raw'?3:1,sampler:'euler',scheduler:'simple',denoise:1,
    ref_position:d.person?'beside (right of target)':'aligned (trained)',
    ref_position_a:d.person?'aligned (trained)':'aligned (trained)',loraStrength:1};
}
function editLoraAvailable(name){
  const norm=s=>String(s||'').replaceAll('\\','/');
  const want=norm(name);
  return loras.some(item=>norm(item)===want||norm(item).endsWith('/'+want));
}
function editLoraName(d){
  const task=editTask(d);
  const pack=editLoras[d.version||'1.2'];
  const primary=pack?.[task];
  if(!primary)throw Error('선택한 편집 LoRA 파일이 정의되지 않았습니다.');
  if(!loras.length||editLoraAvailable(primary))return primary;
  if(task==='general'){
    for(const alt of ['krea2_general_edit_v2_r128.safetensors','krea2_general_edit_v2_r64.safetensors'])
      if(editLoraAvailable(alt))return alt;
  }
  if(task==='identity'&&d.version==='1.2'){
    for(const alt of ['krea2_identity_edit_v1_2.safetensors','krea2_identity_edit_v1_2_r64.safetensors'])
      if(editLoraAvailable(alt))return alt;
  }
  return primary;
}
const key='frame-phone-v1';
const clipKey='frame-phone-krea-clip';
const recentDaysKey='frame-phone-recent-days';
const RECENT_DAY_OPTIONS=[['3','3일'],['7','7일'],['30','1달']];
function savedClip(){try{return localStorage.getItem(clipKey)}catch{return null}}
function recentDays(){
  try{
    const value=localStorage.getItem(recentDaysKey);
    if(value==='7'||value==='30'||value==='3')return value;
  }catch{}
  return '3';
}
function setRecentDays(days){
  const picked=days==='7'||days==='30'?days:'3';
  try{localStorage.setItem(recentDaysKey,picked)}catch{}
  return picked;
}
let stored={};try{stored=JSON.parse(localStorage.getItem(key)||'{}')}catch{}
let lastEditEngine=stored.editEngine||'krea2';
let lastStartedEngineKey=null;
const priorImage=stored.drafts?.image;
const drafts={...stored.drafts,image:stored.drafts?.sceneImage}, jobs=stored.jobs||[], configs={}, locked=new Set(), filesPending=new Set();
let mode=modes[stored.mode]?stored.mode:'image', libRequest=0, modelList=[], loras=[];
const save=()=>{try{localStorage.setItem(key,JSON.stringify({mode,imageEngine:stored.imageEngine||(mode==='image_h3'?'h3':'krea2'),editEngine:editEngine(),drafts:{...drafts,image:priorImage,sceneImage:drafts.image},jobs:jobs.slice(0,40)}))}catch{}};
const message=t=>{$('#notice').textContent=t||''};
const DISCONNECT_NOTICE='PC 연결이 끊겼습니다. ComfyUI(8188)와 Tailscale을 확인하세요.';
function isMemoryFailure(text){
  return /cuda|out of memory|\boom\b|cudamalloc|할당.*(실패|불가)|memory\s*error/i.test(String(text||''));
}
const REF_MAX={image:10,image_h3:10,edit_krea2:2,edit_qwen:10,edit_h3:10,writer:10,tools:10};
const IMAGE_WRITER_PRESETS=[
  ['none','프리셋 없음'],
  ['scene','시트→장면'],
  ['pov','1인칭 POV'],
  ['iphone_flash','아이폰 플래시 스냅'],
];
const IMAGE_WRITER_PRESET_NOTES={
  none:'',
  scene:'Use the character sheet only for facial identity and clothing. Place the person in the user\'s new scene and action. Discard the sheet layout, grey studio backdrop and demonstration poses.',
  pov:'Write a first-person POV still. Only what the photographer sees ahead and their own hands/arms if visible. Do not describe the photographer\'s face or full body.',
  iphone_flash:'Write like an iPhone snapshot with on-camera flash on the subject, hard shadow behind, slight overexposure and handheld framing. Do not convert it into cinematic lighting.',
};
function refMaxFor(k=mode){
  if(k==='image')return REF_MAX.image;
  if(k==='image_h3')return REF_MAX.image_h3;
  if(k==='edit')return REF_MAX['edit_'+editEngine()]||1;
  if(k==='writer')return REF_MAX.writer;
  if(k==='tools')return REF_MAX.tools;
  return 1;
}
function filledToolsExtraRefs(d){
  // sheet = ref_image_0 / identity. Extra UI slots 2..count → image / image2 → ref_image_1…
  const files=[];
  const count=imageRefCount(d,REF_MAX.tools);
  for(let picture=2;picture<=count;picture++){
    const file=d[imageRefKey(picture-1)];
    if(file)files.push({picture,file,key:imageRefKey(picture-1),refIndex:picture-1});
  }
  return files;
}
function normalizeWriterBackend(d){return d?.writerBackend==='gemma4'?'gemma4':'qwen'}
function normalizeImageWriterPreset(d){
  // Legacy writer/photo preset `sheet` (캐릭터 시트 · 정체성 유지) → scene.
  const raw=d?.imagePreset==='sheet'?'scene':d?.imagePreset;
  return IMAGE_WRITER_PRESETS.some(([v])=>v===raw)?raw:(d?.sheet?'scene':'none');
}
function imageRefCount(d,max=refMaxFor()){return Math.min(max,Math.max(1,Number(d?.refCount)||1))}
function imageRefKey(i){return i===1?'image':('image'+i)}
function clearImageRefSlot(owner,slot){
  const key=imageRefKey(slot);
  const d=drafts[owner];
  if(!d)return;
  d[key]='';
  delete d[key+'SelectedFile'];
  if(owner==='edit'&&slot===2){d.person='';delete d.personSelectedFile}
}
function setImageRefCount(owner,next,{min=1,max=refMaxFor(owner)}={}){
  const d=drafts[owner]||(drafts[owner]={});
  const cur=imageRefCount(d,max);
  next=Math.min(max,Math.max(min,Number(next)||min));
  if(next<cur){
    // H3 image / Face Fix: visible extras are slots 1..(count-1) via imageRefKey; Krea/edit use 1..count (slot 1 = target).
    const sheetPrimary=owner==='image_h3'||owner==='tools';
    const firstClear=sheetPrimary?next:next+1;
    const lastClear=sheetPrimary?cur-1:cur;
    for(let slot=firstClear;slot<=lastClear;slot++)clearImageRefSlot(owner,slot);
  }
  d.refCount=String(next);save();draw();
}
function filledKreaRefs(d){
  const files=[];
  const count=imageRefCount(d,REF_MAX.image);
  for(let i=1;i<=count;i++){
    const file=d[imageRefKey(i)];
    if(file)files.push(file);
  }
  return files;
}
function filledH3ExtraRefs(d){
  // Picture 1 is the sheet. Extra UI slots 2..count map to image / image2 / …
  const files=[];
  const count=imageRefCount(d,REF_MAX.image_h3);
  for(let picture=2;picture<=count;picture++){
    const file=d[imageRefKey(picture-1)];
    if(file)files.push({picture,file,key:imageRefKey(picture-1)});
  }
  return files;
}
function filledEditExtraRefs(d){
  // image = edit target (Picture / image_1). Extras: image2… ; Krea2 also accepts legacy person as slot 2.
  const files=[];
  const max=refMaxFor('edit');
  const count=imageRefCount(d,max);
  for(let slot=2;slot<=count;slot++){
    const key=imageRefKey(slot);
    const file=(slot===2&&(d.person||d.image2))?(d.image2||d.person):d[key];
    if(file)files.push({slot,file,key:slot===2&&d.person&&!d.image2?'person':key});
  }
  return files;
}
function refSlotBar(parent,owner,{min=1,max=refMaxFor(owner),label='참조 칸'}={}){
  const d=drafts[owner],count=imageRefCount(d,max);
  const bar=el('div',undefined,'ref-slot-bar');
  const add=button(label+' 추가',()=>setImageRefCount(owner,count+1,{min,max}));
  add.disabled=count>=max;add.title=count>=max?('최대 '+max+'칸'):('빈 '+label+'을 하나 더 만듭니다');
  const remove=button('마지막 칸 제거',()=>setImageRefCount(owner,count-1,{min,max}));
  remove.disabled=count<=min;remove.title=count<=min?('최소 '+min+'칸'):('맨 끝 칸을 없앱니다');
  bar.append(add,remove);
  parent.append(el('p',label+' '+count+' / '+max+' · 빈 칸은 생성 시 무시됩니다.','hint'));
  parent.append(bar);
}
function offlineError(err){
  if(err?.name==='TimeoutError'||err?.name==='AbortError')
    return Error('PC 응답이 지연되고 있습니다. ComfyUI와 Tailscale 연결을 확인하세요.');
  return Error('PC에 연결할 수 없습니다. ComfyUI가 켜져 있는지, Tailscale이 연결됐는지 확인하세요.');
}
async function api(path,options){
  let r;
  try{r=await fetch(path,options)}
  catch(err){throw Object.assign(offlineError(err),{cause:err,offline:true,name:err.name})}
  const text=await r.text();
  let body=null;try{body=text?JSON.parse(text):null}catch{body=null}
  if(!r.ok){
    const err=body?.error;const node=Object.values(body?.node_errors||{})[0]?.errors?.[0];
    const detail=[typeof err==='string'?err:err?.message,node?.details,node?.message].filter(Boolean).join(' · ');
    const gateway=r.status===502||r.status===503||r.status===504||(!body&&text&&/<!DOCTYPE|<html/i.test(text));
    const fallback=gateway
      ?('ComfyUI가 응답하지 않습니다 ('+r.status+'). PC에서 ComfyUI 실행과 Tailscale Serve(→8188)를 확인하세요.')
      :('요청 실패 ('+r.status+')');
    // error may be a string while code sits on the body root (COMFYUI_BUSY).
    const code=(typeof err==='object'&&err?.code)||body?.code;
    throw Object.assign(Error(detail||fallback),{status:r.status,code,offline:!!gateway});
  }
  return body;
}
const post=(p,b)=>api(p,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
const view=(name,type='input')=>{const parts=name.replaceAll('\\','/').split('/');const filename=parts.pop();return '/view?'+new URLSearchParams({filename,subfolder:parts.join('/'),type})};
const presets=['캐릭터 시트 · 얼굴 / 전신 앞 / 전신 뒤','시트 참조 · 다른 장면/행동','1인칭 POV · 촬영자 눈높이','아이폰 핸드헬드 · 일상 사진','없음 · 원작 방식'];
const presetShort=['캐릭터 시트','시트→장면','1인칭 POV','아이폰 핸드헬드','없음'];
// H3 photo presets omit Krea's sheet-*generation* option (presets[0]); that label was previously
// reused as identity-keep (`sheet`) which is removed — keep 시트→장면 and later options only.
const h3PhotoPresets=presets.slice(1);
const h3PhotoShort=presetShort.slice(1);
const H3_PHOTO_PRESET_WRITER={
  [presets[1]]:'scene',
  [presets[2]]:'pov',
  [presets[3]]:'iphone_flash',
  [presets[4]]:'none',
};
function normalizeH3PhotoPreset(d){
  // Stored identity-keep photo preset (old presets[0]) → 시트→장면.
  if(d?.preset===presets[0])return presets[1];
  return h3PhotoPresets.includes(d?.preset)?d.preset:presets[1];
}
function syncH3PhotoPreset(d){
  d.preset=normalizeH3PhotoPreset(d);
  d.imagePreset=H3_PHOTO_PRESET_WRITER[d.preset]||'scene';
  return d;
}
function h3PhotoPresetPromptNote(d){
  syncH3PhotoPreset(d);
  return IMAGE_WRITER_PRESET_NOTES[d.imagePreset]||'';
}
const emptyImage='(이미지 선택 안 함)';
const noDirection='적용 없음';
const cutChoices=[noDirection,'컷 없이 한 번에'];
const cameraChoices=[noDirection,'줌·앞뒤 이동 금지','완전 고정 · 흔들림 없음'];
function filmingChoices(parent,d){
  for(const [name,title,choices] of [['shotMode','컷',cutChoices],['cameraMode','카메라 워크',cameraChoices]]){
    const group=el('fieldset',undefined,'filming-choices');group.append(el('legend',title));
    for(const value of choices){
      const label=el('label'),radio=el('input');radio.type='radio';radio.name=name;radio.value=value;
      radio.checked=(d[name]||noDirection)===value;
      radio.onchange=()=>setDraft(name,value);
      label.append(radio,document.createTextNode(value));group.append(label);
    }
    parent.append(group);
  }
}
function filmingInputs(d){
  return {shot_mode:d.shotMode||noDirection,camera_mode:d.cameraMode||noDirection};
}
const autoSheet='자동 · 영상에 연결된 시트 또는 새로 생성', noBackground='배경 참조 없음';
const redrawPortrait='영상에서 Krea 2 얼굴 다시 생성';
const newSheet='영상에서 시트 전체 새로 생성';
const subjects=[[0,'자동'],[-1,'자동 · 여성'],[-2,'자동 · 남성'],[-3,'두 명 모두'],
  ...Array.from({length:8},(_,i)=>[i+1,'왼쪽부터 '+(i+1)+'번'])];
const subjectCode=value=>subjects.find(([id,title])=>String(id)===String(value)||title===value)?.[0]??0;
let imageRatios, editRatios;
const editRatioAliases={
  '9:16 (Portrait)':'9:16 (Portrait Widescreen)','16:9 (Landscape)':'16:9 (Widescreen)',
  '2:3 (Portrait)':'2:3 (Portrait Photo)','3:4 (Portrait)':'3:4 (Portrait Standard)',
  '3:2 (Landscape)':'3:2 (Photo)','4:3 (Landscape)':'4:3 (Standard)','1:1 (Square)':'1:1 (Square)',
  '21:9 (Landscape)':'21:9 (Ultrawide)'
};
function migrateEditRatio(value,options=editRatios){
  if(!value)return options?.[0]||value;
  if(options?.includes(value))return value;
  if(editRatioAliases[value]&&options?.includes(editRatioAliases[value]))return editRatioAliases[value];
  const prefix=String(value).split(' ')[0];
  return options?.find(item=>item.startsWith(prefix+' '))||options?.[0]||value;
}
function closestEditRatio(width,height,options=editRatios){
  const target=width/Math.max(1,height);
  let best=options[0],score=Infinity;
  for(const item of options){
    const [a,b]=item.split(' ')[0].split(':').map(Number);
    const diff=Math.abs(a/b-target);
    if(diff<score){score=diff;best=item}
  }
  return best;
}
async function measureImageSize(name){
  const img=new Image();
  await new Promise((ok,err)=>{img.onload=ok;img.onerror=()=>err(Error('이미지를 열 수 없습니다.'));img.src=view(name)});
  if(!img.naturalWidth)throw Error('이미지 크기를 읽을 수 없습니다.');
  return {width:img.naturalWidth,height:img.naturalHeight};
}
function need(v,label){if(!v)throw Error(label+'을(를) 선택하세요.');return v}
function imageSamplingDefaults(){
  const g=configs.image.graph,s=g[7].inputs;
  return {steps:s.steps,cfg:s.cfg,sampler:s.sampler_name,scheduler:s.scheduler,denoise:s.denoise,
    weightDtype:g[1].inputs.weight_dtype,clipName:g[2].inputs.clip_name,vaeName:g[3].inputs.vae_name};
}
const uuid=()=>Array.from(crypto.getRandomValues(new Uint8Array(16)),v=>v.toString(16).padStart(2,'0')).join('').replace(/^(........)(....)(....)(....)(............)$/,'$1-$2-$3-$4-$5');
function defaults(k){
  const g=configs[k]?.graph, n=i=>g[i].inputs;
  if(k==='writer')return {prompt:'',engine:'h3_video',wmode:'T2VA',target:'video',thinking:'off',model:'',written:'',
    writerBackend:'qwen',writingStyle:'faithful',imagePreset:'scene',refCount:'1',autoVram:'on'};
  if(k==='image')return {prompt:n(67).value,fixedConditions:n(68).value,branch:String(n(19).index),preset:n(64).preset,canvasRatio:n(21).aspect_ratio,megapixels:n(21).megapixels,image:'',refCount:'1',
    writerBackend:'qwen',writingStyle:'enriched',imagePreset:'none',
    instructionMode:String(n(29).value),rule32:n(32).value,rule33:n(33).value,rule34:n(34).value,rule35:n(35).value,
    negative:n(5).text,rebalance:String(n(28).index),upscale:n(26).mode,qualityTier:n(45).mode,
    seed:n(7).seed,unet:n(1).unet_name,imageSheetMethod:n(64).sheet_method||'한 장으로 생성',imageSheetQuality:n(7).sheet_quality||'20스텝',...imageSamplingDefaults()};
  if(k==='image_h3')return {prompt:'',sheet:'',refCount:'1',image:'',branch:'ref',canvasRatio:'9:16 (Portrait)',megapixels:1.5,
    preset:presets[1],queueWriter:false,writerBackend:'gemma4',writingStyle:'faithful',imagePreset:'scene',autoVram:'on',
    seed:n(7).seed,seedPolicy:'random',steps:n(7).steps,cfg:n(7).cfg,sampler:n(7).sampler_name,scheduler:n(7).scheduler,denoise:n(7).denoise,
    unet:n(1).unet_name,weightDtype:n(1).weight_dtype,clipName:n(2).clip_name,vaeName:n(3).vae_name,useVaeRef:true};
  if(k==='edit'){
    const eng=editEngine();
    const eg=(configs[editConfigKey()]||configs.edit)?.graph;
    if(eng==='qwen'&&eg){
      const sampler=eg[6].inputs;
      return {engine:'qwen',prompt:eg[5].inputs.prompt||'',image:'',person:'',refCount:'1',
        writerBackend:'qwen',writingStyle:'enriched',imagePreset:'none',
        resolution:Number(eg[5].inputs.resolution||0),
        seed:sampler.seed,seedPolicy:'random',steps:8,cfg:1,sampler:'euler',scheduler:'simple',denoise:1,
        unet:eg[1].inputs.unet_name,weightDtype:eg[1].inputs.weight_dtype||'default',
        clipName:eg[2].inputs.clip_name,vaeName:eg[3].inputs.vae_name};
    }
    if(eng==='h3'&&eg){
      const sampler=eg[7].inputs;
      return {engine:'h3',prompt:eg[5].inputs.prompt||'',image:'',person:'',refCount:'1',
        writerBackend:'qwen',writingStyle:'enriched',imagePreset:'none',useVaeRef:true,
        seed:sampler.seed,seedPolicy:'random',steps:6,cfg:1,sampler:'euler',scheduler:'simple',denoise:1,
        unet:eg[1].inputs.unet_name,weightDtype:eg[1].inputs.weight_dtype||'default',
        clipName:eg[2].inputs.clip_name,vaeName:eg[3].inputs.vae_name};
    }
    const patch=n(7),pos=n(10),sampler=n(12);
    return {engine:'krea2',prompt:pos.prompt,image:'',person:'',refCount:'1',
      writerBackend:'qwen',writingStyle:'enriched',imagePreset:'none',version:'1.2',task:'identity',recipe:'turbo',
      ratioMode:'auto',canvasRatio:n(9).aspect_ratio,megapixels:n(9).megapixels,seed:sampler.seed,seedPolicy:'random',
      unet:n(1).unet_name,weightDtype:n(1).weight_dtype,clipName:n(2).clip_name,vaeName:n(3).vae_name,
      grounding_px:pos.grounding_px,ref_boost:patch.ref_boost,ref_boost_a:patch.ref_boost_a,fit_mode:patch.fit_mode,
      ref_position:patch.ref_position,ref_position_a:patch.ref_position_a,loraStrength:n(4).strength_model,
      steps:sampler.steps,cfg:sampler.cfg,sampler:sampler.sampler_name,scheduler:sampler.scheduler,denoise:sampler.denoise};
  }
  if(k==='video')return {prompt:'',branch:'ref',image:'',last:'',person:'',background:'',
    frameUse:'first',useSheet:false,sheet:'',sheetMethod:'한 장으로 생성',sheetQuality:'20스텝',
    pov:n(4).pov?'on':'off',speed:String(n(2).value),seconds:n(4).seconds,scale:n(4).scale,ratio:n(4).aspect_ratio,seed:n(3).noise_seed};
  if(k==='tools'){
    const track=g?.[163]?.inputs||{},load=g?.[260]?.inputs||{};
    return {video:'',sheet:'',refCount:'1',image:'',
      faceSelect:track.select||'largest_face',faceIndex:String(track.select_index??0),
      identityTrack:track.identity_track===false?'off':'on',
      frameCap:String(load.frame_load_cap||0)};
  }
  return {prompt:n(2).value,video:'',sheet:n(41).sheet===autoSheet?'':n(41).sheet,withoutSheet:n(41).without_sheet,sheetQuality:n(41).quality||'20스텝',
    sheetMethod:g[101]?.inputs.method||'한 장으로 생성',
    background:n(20).background===noBackground?'':n(20).background,restore:String(n(48).value),seedvrContinuation:true,
    speed:String(n(22).value),length:n(20).length,brow:n(43)['눈썹 결'],skin:n(43)['피부톤'],person:subjectCode(g[57]?.inputs.value??n(41).person),seed:n(32).noise_seed};
}
function setDraft(k,v,owner=mode){drafts[owner][k]=v;save()}
window.addEventListener('storage',event=>{
  if(event.key!==clipKey||!event.newValue||!drafts.image)return;
  drafts.image.clipName=event.newValue;
  const picker=document.querySelector('[name=clipName]');
  if(picker)picker.value=event.newValue;
});
function selectedSource(draft,name,previous){
  const value=draft?.[name],selected=draft?.[name+'SelectedFile'];
  if(!value)return draft?.[previous];
  return selected?.value===value?selected:{value,label:value.split('/').pop()};
}
function selectMedia(owner,name,value,label){
  if(!value&&drafts[owner][name]){
    const previous=owner==='video'&&name==='image'?'lastFirstFrame':
      owner==='extend'&&name==='video'?'lastSourceVideo':owner==='extend'&&name==='manual'?'lastManualFrame':null;
    if(previous)drafts[owner][previous]=selectedSource(drafts[owner],name,previous);
  }
  if(owner==='extend'&&name==='video'&&drafts[owner].video!==value){
    drafts.extend.sheet='';delete drafts.extend.sheetSelectedFile;
    drafts.extend.sheetB='';delete drafts.extend.sheetBSelectedFile;
    queueMicrotask(()=>refreshMedia('extend','sheetB'));
    queueMicrotask(()=>refreshMedia('extend','sheet'));
  }
  drafts[owner][name]=value;drafts[owner][name+'SelectedFile']={value,label};save();
  if(owner==='extend'&&['sheet','sheetB','video'].includes(name))queueMicrotask(refreshSheetLibrary);
}
function refreshMedia(owner,name){
  if(mode!==owner)return;
  const old=document.querySelector('.asset[data-input="'+name+'"]');
  if(old){const fragment=document.createDocumentFragment();media(fragment,name,old.dataset.title,old.dataset.kind);old.replaceWith(fragment)}
  $('#run').disabled=locked.has(owner)||Array.from(filesPending).some(key=>key.startsWith(owner+':'));
}
async function unloadWriterIfLoaded(){
  let status;
  try{status=await api('/h3studio/status',{cache:'no-store'})}catch{return null}
  const resident=status?.prompt_residency?.direct?.loaded||status?.loaded;
  if(!resident)return status;
  try{
    await api('/h3studio/unload',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({family:status.selected_model_family||'gguf',
        model_id:status.prompt_residency?.direct?.model_id||status.loaded_model_id||undefined})});
  }catch{/* Best-effort: H3 still needs Comfy unload below. */}
  return status;
}
function comfyQueueBusy(status){
  return Number(status?.comfyui?.queue_running||0)>0||Number(status?.comfyui?.queue_pending||0)>0;
}
function liveQueueBusy(){
  return Boolean(liveQueue&&(liveQueue.running?.length||liveQueue.pending?.length));
}
function appendStageProgress(host,stages,{empty='실행 중 · 단계 정보 대기'}={}){
  if(!stages?.length){host.append(el('span',empty,'hint'));return}
  for(const s of stages){
    const measured=s.max>1||s.value>0;
    const line=el('div',undefined,'queue-stage');
    const label=s.max>1?'스텝 진행 · '+s.name:'현재 단계 · '+s.name;
    line.append(el('span',label));
    if(measured&&s.max>0){
      const value=Math.min(s.max,Math.max(0,s.value));
      const pct=Math.round(100*Math.min(1,value/s.max));
      const bar=el('progress');bar.max=s.max;bar.value=value;bar.setAttribute('aria-label',s.name+' 단계 진행률');
      const unit=s.max>1?'스텝 ':'';
      line.append(el('b',unit+value+' / '+s.max+' · '+pct+'%'),bar);
    }else line.append(el('small','처리 중'));
    host.append(line);
  }
}
function progressForJob(jobId){
  const own=jobs.find(j=>j.id===jobId);
  if(own?.prep){
    const prepIndex=prepQueue.findIndex(item=>item.id===jobId);
    const label=({queued:'접수됨 · 준비 대기',vram:'모델 메모리 정리',writer:'프롬프트 작성',prompt:'생성 대기열 접수',
      enrich:'프롬프트 작성'})[own.prep]||'처리 중';
    if(prepActive?.id===jobId)return {phase:'running',stages:[{name:label,value:0,max:0}],pendingIndex:-1};
    if(prepIndex>=0)return {phase:'pending',stages:[],pendingIndex:prepIndex};
  }
  if(!liveQueue||!jobId)return null;
  const running=liveQueue.running?.find(j=>j.id===jobId);
  if(running)return {phase:'running',stages:running.stages||[],pendingIndex:-1};
  const pendingIndex=liveQueue.pending?.findIndex(j=>j.id===jobId)??-1;
  if(pendingIndex>=0)return {phase:'pending',stages:[],pendingIndex};
  return null;
}
const prepQueue=[];
let prepActive=null,prepPumping=false;
function studioJobTitle(k,d){
  if(k==='image')return 'Krea 2 이미지 생성';
  if(k==='image_h3')return 'H3 이미지 생성';
  if(k==='edit')return ({krea2:'Krea 2 이미지 편집',qwen:'Qwen 이미지 편집',h3:'H3 이미지 편집'})[d?.editEngine||editEngine()]||'이미지 편집';
  if(k==='video')return 'H3 영상 생성';
  if(k==='extend')return 'H3 영상 이어가기';
  if(k==='tools')return 'H3 Face Fix';
  return modes[k]?.[1]||k;
}
function needsClientEnrich(k,d){
  if(k==='edit')return true;
  if(k==='image'&&normalizeWriterBackend(d)==='gemma4')return true;
  if(k==='image_h3'&&d.queueWriter)return true;
  return false;
}
function engineKeyFor(k,d){
  if(k==='image')return 'image:krea2';
  if(k==='image_h3')return 'image:h3';
  if(k==='edit')return 'edit:'+(d.editEngine||editEngine());
  return k;
}
async function prepareQueuedStudioJob(k,d,{label}){
  const engineKey=engineKeyFor(k,d);
  if(needsClientEnrich(k,d)){
    await prepareWhenJobStarts(label,engineKey);
    return;
  }
  // Enrich가 없으면 Comfy 대기열에 바로 쌓는다. 엔진 전환만 대기열이 비었을 때 VRAM 정리.
  let status=null;
  try{status=await api('/h3studio/status',{cache:'no-store',signal:AbortSignal.timeout(12000)})}
  catch(err){if(err.offline)throw err}
  if(lastStartedEngineKey!==engineKey&&!(comfyQueueBusy(status)||liveQueueBusy())){
    await prepareEngineVram({label:label+'용 메모리'});
  }
  lastStartedEngineKey=engineKey;
  if(engineKey.startsWith('edit:'))lastEditEngine=engineKey.slice(5);
}
function setPrepStatus(job,prep,text){
  if(!job)return;
  job.prep=prep;job.status='처리 중';
  if(text&&mode===job.k)message(text);
  save();renderQueue();refreshActiveJobProgress();
  if(mode===job.k)$('#result')&&showResult();
}
function cancelPrepJob(id){
  const idx=prepQueue.findIndex(item=>item.id===id);
  if(idx>=0){
    const [item]=prepQueue.splice(idx,1);
    const own=jobs.find(j=>j.id===item.id);
    if(own){own.status='취소됨';own.prep=null;own.error='대기 중 준비를 취소했습니다.';save()}
    renderQueue();if(mode===item.k)showResult();
    return true;
  }
  if(prepActive?.id===id){prepActive.cancel=true;return true}
  return false;
}
async function waitComfyQueueIdle({label='작업',timeoutMs=1800000}={}){
  // Hold until this client can start at the front — menu toggles must not free VRAM early.
  const started=Date.now();
  while(Date.now()-started<timeoutMs){
    let status=null;
    try{status=await api('/h3studio/status',{cache:'no-store',signal:AbortSignal.timeout(12000)})}
    catch(err){if(err.offline)throw err}
    if(!(comfyQueueBusy(status)||liveQueueBusy()))return status;
    message(label+' · 대기열 앞자리가 되면 시작합니다…');
    await new Promise(resolve=>setTimeout(resolve,1200));
  }
  throw Error('대기열이 비지 않아 '+label+'을(를) 시작하지 못했습니다.');
}
async function prepareWhenJobStarts(label,engineKey){
  let status=null;
  try{status=await api('/h3studio/status',{cache:'no-store',signal:AbortSignal.timeout(12000)})}
  catch(err){if(err.offline)throw err}
  const wasBusy=comfyQueueBusy(status)||liveQueueBusy();
  await waitComfyQueueIdle({label});
  // Unload only when this job can start and the engine (or prior queue work) needs a switch.
  if(wasBusy||lastStartedEngineKey!==engineKey){
    await prepareEngineVram({label:label+'용 메모리'});
  }
  lastStartedEngineKey=engineKey;
  if(engineKey?.startsWith('edit:'))lastEditEngine=engineKey.slice(5);
}
async function prepareEngineVram({label='모델 메모리',requireIdle=true}={}){
  let status;
  try{status=await api('/h3studio/status',{cache:'no-store',signal:AbortSignal.timeout(12000)})}
  catch(err){
    // Keep timeout/offline wording from api(); do not collapse every failure into a fake disconnect.
    if(err.offline||err.code==='COMFYUI_BUSY')throw err;
    throw Object.assign(Error('PC VRAM 상태를 확인할 수 없습니다. ComfyUI 연결을 확인하세요.'),{cause:err,offline:true});
  }
  if(status?.comfyui?.available!==true)throw Error('PC VRAM 상태를 확인할 수 없습니다.');
  if(requireIdle&&comfyQueueBusy(status))
    throw Object.assign(Error('PC가 생성 중입니다. 대기열이 끝난 뒤 다시 시도하세요.'),{code:'COMFYUI_BUSY'});
  await unloadWriterIfLoaded();
  // Server-side unload catches weights /free alone can miss on DynamicVRAM, then free twice.
  try{await api('/mobile/prepare-vram',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}',signal:AbortSignal.timeout(60000)})}
  catch(err){if(err.code==='COMFYUI_BUSY'||err.status===409)throw Object.assign(Error(err.message||'PC가 생성 중입니다.'),{code:'COMFYUI_BUSY'});}
  for(let round=0;round<2;round++){
    let r;
    try{r=await fetch('/free',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({unload_models:true,free_memory:true}),signal:AbortSignal.timeout(30000)})}
    catch(err){throw Object.assign(offlineError(err),{cause:err,offline:true,name:err.name})}
    if(!r.ok)throw Error('PC의 '+label+'를 해제할 수 없습니다.');
    if(round===0)await new Promise(resolve=>setTimeout(resolve,500));
  }
  let previous=null,stable=0;
  for(let attempt=0;attempt<30;attempt++){
    await new Promise(resolve=>setTimeout(resolve,400));
    try{status=await api('/h3studio/status',{cache:'no-store',signal:AbortSignal.timeout(8000)})}catch{break}
    if(status?.comfyui?.available!==true)break;
    if(comfyQueueBusy(status))throw Object.assign(Error('대기열이 다시 시작됐습니다. VRAM 정리 전에 생성이 끼어들었습니다.'),{code:'COMFYUI_BECAME_BUSY'});
    if(Number(status.comfyui.loaded_models||0)===0){
      const free=Number(status.gpu_memory?.free_mb);
      const flat=!Number.isFinite(free)||(previous!=null&&Math.abs(free-previous)<=96);
      stable=flat?stable+1:1;
      previous=Number.isFinite(free)?free:null;
      if(stable>=2)return status;
    }else{stable=0;previous=null}
  }
  return status||null;
}
async function openMode(k,{imageEngine}={}){
  // Explicit engine from the Krea/H3 toggle wins. Nav "이미지" restores the saved preference.
  if(imageEngine==='krea2'||imageEngine==='h3')stored.imageEngine=imageEngine;
  if(k==='image'&&stored.imageEngine==='h3')k='image_h3';
  else if(k==='image')stored.imageEngine='krea2';
  if(k==='image_h3')stored.imageEngine='h3';
  mode=k;save();$('#fields').replaceChildren();$('#result').replaceChildren();message('');$('#run').disabled=true;
  $('#writer-result-link').hidden=true;
  if(k==='writer'){
    drafts.writer??=defaults('writer');
    showResult();void syncLatestWriter();
  }
  $('#heading').textContent=modes[k][1];$('#engine').textContent=modes[k][2];$('#run').textContent=modes[k][3];
  for(const b of document.querySelectorAll('nav button')){
    if(b.dataset.mode===imageNavMode(k))b.setAttribute('aria-current','page');else b.removeAttribute('aria-current');
  }
  try{
    // Engine menu toggles only change the next-job preference — never unload here.
    const configKey=k==='edit'?editConfigKey():k==='tools'?toolsConfigKey():k;
    if(k!=='writer'&&!configs[configKey])configs[configKey]=await api('/mobile/config/'+configKey);
    if(k==='tools')configs.tools=configs[configKey];
    if(k==='edit'&&!configs.edit)configs.edit=await api('/mobile/config/edit');
    try{await refreshProjects()}catch{/* Project list is optional for other tabs. */}
    if(isImageMode(k)&&!imageRatios){
      const spec=(await api('/object_info/Resolution')).Resolution.input.required.aspect_ratio;
      imageRatios=Array.isArray(spec[0])?spec[0]:spec[1].options;
    }
    if(k==='edit'&&editEngine()==='krea2'&&!editRatios){
      const spec=(await api('/object_info/ResolutionSelector')).ResolutionSelector.input.required.aspect_ratio;
      editRatios=Array.isArray(spec[0])?spec[0]:spec[1].options;
    }
    if(k==='writer'&&(drafts.writer?.engine||'h3_video')==='h3_video'&&!modelList.length)
      modelList=(await api('/h3studio/models')).models.filter(m=>m.runtime_ready && m.family==='gguf');
    const saved=drafts[k];
    if(k==='edit'){
      const keep={image:saved?.image,person:saved?.person,prompt:saved?.prompt,refCount:saved?.refCount||'1',
        writerBackend:saved?.writerBackend==='gemma4'?'gemma4':'qwen',
        writingStyle:saved?.writingStyle==='faithful'?'faithful':'enriched',
        imagePreset:normalizeImageWriterPreset(saved||{}),english:saved?.english,
        imageSelectedFile:saved?.imageSelectedFile,personSelectedFile:saved?.personSelectedFile};
      for(let i=2;i<=10;i++){
        const key=imageRefKey(i);
        if(saved?.[key])keep[key]=saved[key];
        if(saved?.[key+'SelectedFile'])keep[key+'SelectedFile']=saved[key+'SelectedFile'];
      }
      const switched=saved?.engine&&saved.engine!==editEngine();
      drafts.edit={...defaults('edit'),...(switched?{}:saved),...keep,engine:editEngine()};
    }else drafts[k]={...defaults(k),...saved};
    if(drafts[k]?.imagePreset!==undefined)drafts[k].imagePreset=normalizeImageWriterPreset(drafts[k]);
    if(k==='image_h3')syncH3PhotoPreset(drafts[k]);
    if(k==='extend'&&saved&&!saved.seedvrContinuation){
      drafts.extend.restore='1';drafts.extend.seedvrContinuation=true;save();
    }
    if(k==='image'&&!saved&&priorImage){
      const d=Object.assign(drafts.image,priorImage),photo=d.branch==='1',preset=d.preset!==presets[presets.length-1];
      if(photo&&!preset&&priorImage.instructionMode===undefined&&priorImage.prompt)d['rule'+imageRuleId(d)]=priorImage.prompt;
      const scene=preset?(priorImage.sceneRequest??(photo?priorImage.prompt:'')):'';
      d.prompt=[photo?'':priorImage.prompt,scene].filter(Boolean).join('\n');save();
    }
    if(k==='image'){
      drafts.image.clipName=savedClip()||drafts.image.clipName;
      const old=saved??priorImage;
      if(old?.canvasRatio===undefined && old?.shape!==undefined)
        drafts.image.canvasRatio=String(old.shape)==='1'?'9:16 (Portrait)':'16:9 (Landscape)';
    }
    if(k==='edit'&&editEngine()==='krea2'){
      drafts.edit.ratioMode??='auto';
      drafts.edit.canvasRatio=migrateEditRatio(drafts.edit.canvasRatio,editRatios);
    }
    if(mode!==k)return;
    if(isImageMode(k))$('#engine').textContent=configs[k].name;
    if(k==='edit'){
      const cfg=configs[editConfigKey()]||configs.edit;
      $('#engine').textContent=cfg?.name||EDIT_ENGINES[editEngine()].label;
      modes.edit[2]=EDIT_ENGINES[editEngine()].label;
    }
    draw();window.scrollTo(0,0);
    if(k==='writer'&&drafts.writer.pendingWriter&&!locked.has(k))void submitStudio();
  }catch(e){
    if(mode===k){
      message(e?.message||String(e));
      // Keep the generate button usable even when config/VRAM prep fails mid-open.
      try{draw()}catch{
        $('#run').disabled=locked.has(k)||Array.from(filesPending).some(x=>x.startsWith(k+':'));
        $('#run').textContent=modes[k]?.[3]||'다시 시도';
      }
    }
  }
}
function field(parent,name,label,type,opts={}){
  const wrap=el('label',undefined,'field'), d=drafts[mode];wrap.append(el('span',label));let input;
  if(type==='select'){
    input=el('select');for(const o of opts.items){const [v,t]=Array.isArray(o)?o:[o,o];input.add(new Option(t,v))}
  }else {input=el(type==='area'?'textarea':'input');if(type!=='area')input.type=type;
    for(const a of ['min','max','step','placeholder','required'])if(opts[a]!==undefined)input[a]=opts[a]}
  input.name=name;input.value=d[name]??'';const owner=mode;
  input.oninput=()=>setDraft(name,input.value,owner);
  if(opts.refresh)input.onchange=()=>draw();
  wrap.append(input);parent.append(wrap);return input;
}
function segment(parent,name,items){
  const box=el('div',undefined,'segments');for(const [value,title] of items){const b=button(title,()=>{setDraft(name,value);draw()});
    b.setAttribute('aria-pressed',String(String(drafts[mode][name])===value));box.append(b)}parent.append(box);
}
function modal(title){const d=$('#panel');$('#panel-title').textContent=title;$('#panel-body').replaceChildren();if(!d.open)d.showModal();return $('#panel-body')}
$('#close').onclick=()=>$('#panel').close();$('#panel').addEventListener('close',()=>{++libRequest;$('#panel-body').replaceChildren()});
function gallerySibling(row,dir,{skipFailed=false}={}){
  let node=row?.[dir];
  while(node&&skipFailed&&node.classList.contains('is-failed'))node=node[dir];
  return node||null;
}
function resultNavigation(back,row,hasMore=()=>false,loadMore,{prevLabel='이전',nextLabel='이후',skipFailed=false}={}){
  // Gallery prev/next across completed result rows — not video-tab story slots.
  const bar=el('div',undefined,'result-nav');
  const previous=button(prevLabel,()=>gallerySibling(row,'previousElementSibling',{skipFailed})?.click());
  const next=button(nextLabel,async()=>{
    next.disabled=true;
    while(bar.isConnected&&!gallerySibling(row,'nextElementSibling',{skipFailed})&&hasMore()){
      if(!await loadMore())break;
    }
    if(!bar.isConnected)return;
    const target=gallerySibling(row,'nextElementSibling',{skipFailed});
    next.disabled=!target&&!hasMore();
    if(target)target.click();
    else if(hasMore())bar.querySelector('.hint').textContent='다음 사진을 불러오지 못했습니다. 다시 눌러 주세요.';
  });
  previous.disabled=!gallerySibling(row,'previousElementSibling',{skipFailed});
  next.disabled=!gallerySibling(row,'nextElementSibling',{skipFailed})&&!hasMore();
  const hint=el('span','','hint');hint.setAttribute('role','status');
  if(back)bar.append(back);
  bar.append(previous,next,hint);return bar;
}
function resultTitleRow(title,nav){
  const row=el('div',undefined,'result-title-row');
  row.append(el('h3',title),nav);
  return row;
}
async function library(name,kind,title,archive=false,{preferProject=false,projectRoot=null}={}){
  const owner=mode, body=modal(title), panel=$('#panel'), session=++libRequest;
  const active=()=>panel.open&&session===libRequest;
  body.textContent='PC 폴더를 여는 중…';
  let response;try{response=await fetch('/mobile/folders')}catch{if(active())body.textContent='PC에 연결할 수 없습니다. 연결 상태를 확인해 주세요.';return}
  if(!active())return;
  if(!response.ok){body.textContent='PC 폴더를 열 수 없습니다.';return}
  let sources=await response.json(), previous={};if(!active())return;
  const memoryKey=(archive?'phone-results-':'phone-media-')+kind;
  try{previous=JSON.parse(localStorage.getItem(memoryKey)||'{}')}catch{}
  const wantProject=projectRoot||((preferProject||!archive)&&activeProject?.id?('project:'+activeProject.id):null);
  if(archive){
    if(wantProject&&sources.roots.some(s=>s.id===wantProject))
      sources.roots=sources.roots.filter(s=>s.id===wantProject||s.id==='output');
    else sources.roots=sources.roots.filter(s=>s.id==='output');
  }
  let root=previous.root||(archive?'recent':'input'), path=previous.path||'', serial=0, timer;
  const recent='recent';
  if(wantProject&&sources.roots.some(s=>s.id===wantProject)){root=wantProject;path=''}
  if(root!==recent&&!sources.roots.some(s=>s.id===root)){root=archive?recent:'input';path=''}
  const remember=()=>{try{localStorage.setItem(memoryKey,JSON.stringify({root,path}))}catch{}};
  const sourceId=()=>root===recent?'output':root;
  const url=(part,file,v='')=>'/mobile/preview/'+part+'?'+new URLSearchParams({root:sourceId(),path:file,v});
  const select=el('select'), location=el('label',undefined,'field');
  location.append(el('span',archive?'보기 위치':'가져올 위치'),select);
  function options(){select.replaceChildren();for(const s of sources.roots)select.add(new Option(s.label,s.id));
    select.add(new Option(archive?'최근 저장된 파일 (최대 120개)':'최근 생성 결과',recent));select.value=root}
  options();
  const manage=el('details',undefined,'folder-settings');manage.append(el('summary','폴더 경로 설정'));
  const jumpLabel=el('label',undefined,'field'), jump=el('input'), jumpStatus=el('p','','hint');
  jump.placeholder='예: DirectVideo 또는 PC 폴더 전체 경로';jumpStatus.setAttribute('role','status');
  jumpLabel.append(el('span','이동할 폴더 경로'),jump);manage.append(jumpLabel,button('이 경로로 이동',async()=>{
    try{const found=await api('/mobile/locate?'+new URLSearchParams({root:sourceId(),path:jump.value}));if(!active())return;
      root=found.root;select.value=root;manage.open=false;jumpStatus.textContent='';go(found.path)}
    catch(e){jumpStatus.textContent=e.message}
  }),jumpStatus);
  if(sources.local){
    const label=el('label',undefined,'field'), input=el('input');input.placeholder='D:\\촬영 자료\\참조 사진';label.append(el('span','PC 폴더 전체 경로'),input);
    const note=el('p','','hint');note.setAttribute('role','status');
    const add=button('폴더 등록',async()=>{try{
      const saved=await post('/mobile/folders',{path:input.value});sources=await api('/mobile/folders');root=saved.id;path='';
      options();manage.open=false;input.value='';note.textContent='';search.value='';await load();
    }catch(e){note.textContent=e.message}});manage.append(label,add,note);
  }else manage.append(el('p','PC에서 127.0.0.1:8188/mobile을 열고 이 메뉴에 폴더 경로를 한 번 등록하세요. 다음에 파일 선택창을 열면 아이폰에서도 고를 수 있습니다.','hint'));
  const crumb=el('div',undefined,'folder-crumb'), search=el('input',undefined,'search'), grid=el('div',undefined,'media-grid');
  search.type='search';search.placeholder='이 위치에서 이름 검색';search.setAttribute('aria-label','파일명 검색');
  const status=el('p','','picker-status'),more=button('더 보기',()=>load(next));status.setAttribute('role','status');
  let next=null, recentNames=null;
  const directories=el('details',undefined,'picker-directories'),dirTitle=el('summary'),dirItems=el('div');
  directories.append(dirTitle,dirItems);directories.hidden=true;
  const browser=el('div'),detail=el('div');
  if(archive)browser.append(button('완료된 작업으로',openCompleted));
  browser.append(location);if(!archive)browser.append(manage);
  browser.append(crumb,search,status,directories,grid,more);body.replaceChildren(browser,detail);
  function go(sub){path=sub;search.value='';load()}
  select.onchange=()=>{root=select.value;go('')};
  function breadcrumbs(){crumb.replaceChildren();
    if(root===recent)return;
    const parts=path?path.split('/'):[];
    const up=button('상위 폴더',()=>go(parts.slice(0,-1).join('/')));up.disabled=!parts.length;
    crumb.append(up,el('span',[select.selectedOptions[0].text,...parts].join(' / ')))}
  let libraryScroll=0;
  function preview(entry,file,opener){
    if(!browser.hidden)libraryScroll=panel.scrollTop;
    browser.hidden=true;detail.replaceChildren();panel.scrollTop=0;
    const back=button('목록으로',()=>{detail.replaceChildren();browser.hidden=false;opener.focus({preventScroll:true});panel.scrollTop=libraryScroll});
    const full=el(kind==='image'?'img':'video',undefined,'preview');full.src=url('file',file,entry.v);
    if(kind==='image')full.alt=entry.name;else{full.controls=true;full.playsInline=true;full.preload='metadata';full.poster=url('thumb',file,entry.v)}
    const info=el('p','','hint');info.setAttribute('role','status');full.onerror=()=>{info.textContent=kind==='video'?'파일이 이동되었거나 이 브라우저에서 재생할 수 없는 형식입니다.':'사진을 표시할 수 없습니다.'};
    detail.append(archive?resultNavigation(back,opener,()=>next!==null,()=>load(next)):back,el('p',entry.name,'preview-name'),full,info);back.focus();
    if(archive){const link=el('a','원본 파일 열기','download');link.href=full.src;link.target='_blank';link.rel='noopener';detail.append(link);
      if(kind==='image'&&sourceId()==='output')detailAction(detail,file);return}
    const use=button('이 파일 사용',async()=>{use.disabled=true;back.disabled=true;info.textContent='PC에서 입력 파일을 준비하는 중…';
      try{const chosen=await post('/mobile/import-media',{root:sourceId(),path:file});
        if(!active())return;selectMedia(owner,name,chosen.name,entry.name);
        panel.close();refreshMedia(owner,name)}
      catch(e){info.textContent=e.message;use.disabled=false;back.disabled=false}});
    use.className='use-media';detail.append(use);
  }
  function card(entry){
    const file=root===recent?entry.name:[path,entry.name].filter(Boolean).join('/');
    if(entry.folder){const b=button('',()=>go(file));b.className='folder-item';b.append(el('span','폴더','folder-type'),el('span',entry.name));dirItems.append(b);return}
    const label=entry.name.split('/').pop(), b=button('',()=>preview({...entry,name:label},file,b)), pic=el('img');
    b.className='media-item';b.setAttribute('aria-label',label+' 미리보기');pic.loading='lazy';pic.alt='';pic.src=url('thumb',file,entry.v);
    const box=el('span',undefined,'media-tile');box.append(pic);
    pic.onerror=()=>{pic.remove();box.append(el('span','미리보기 없음','tile-error'))};
    if(kind==='video')box.append(el('span','▶ 영상','movie-mark'));b.append(box,el('span',label,'tile-name'));grid.append(b);
  }
  async function load(offset=0){
    const turn=++serial;clearTimeout(timer);if(!offset){grid.replaceChildren();dirItems.replaceChildren();directories.hidden=true;panel.scrollTop=0}
    breadcrumbs();status.textContent='목록을 불러오는 중…';more.hidden=true;
    try{let rows;
      if(root===recent){
        if(!recentNames)recentNames=await api('/mobile/library?'+new URLSearchParams({kind,area:'output'}));
        const hits=recentNames.filter(s=>s.toLowerCase().includes(search.value.toLowerCase()));
        rows={entries:hits.slice(offset,offset+48).map(name=>({name})),next:offset+48<hits.length?offset+48:null};
      }else rows=await api('/mobile/browse?'+new URLSearchParams({kind,root,path,q:search.value,offset}));
      if(!active()||turn!==serial)return;rows.entries.forEach(card);next=rows.next;more.hidden=next===null;
      const count=dirItems.childElementCount;directories.hidden=!count;dirTitle.textContent='하위 폴더 ('+count+')';
      if(!offset)directories.open=!grid.childElementCount||count<=3;
      status.textContent=grid.children.length||count?'':(search.value?'검색 결과가 없습니다.':'이 위치에 표시할 폴더나 파일이 없습니다.');remember();return true;
    }catch(e){if(active()&&turn===serial)status.textContent=e.message}
  }
  search.oninput=()=>{++serial;grid.replaceChildren();directories.hidden=true;more.hidden=true;
    status.textContent='검색 중…';clearTimeout(timer);timer=setTimeout(load,150)};
  await load();
}
function media(parent,name,title,kind,badge){
  const owner=mode, val=drafts[owner][name], box=el('div',undefined,'asset'),row=el('div',undefined,'pick');
  Object.assign(box.dataset,{input:name,title,kind});
  if(badge!==undefined)box.dataset.refIndex=String(badge);
  const token=owner+':'+name, pending=filesPending.has(token), what=kind==='image'?'이미지':'영상';
  const caption=el('strong',undefined,'caption');
  if(badge!==undefined){const mark=el('span',String(badge),'ref-num');mark.title=badge+'번 사진';caption.append(mark)}
  caption.append(document.createTextNode(title));
  box.append(caption);
  if(val && !(owner==='extend' && ['sheet','sheetB'].includes(name) && [redrawPortrait,newSheet].includes(val))){
    const selected=drafts[owner][name+'SelectedFile'], filename=selected?.value===val?selected.label:val.split('/').pop();
    const poster='/mobile/preview/thumb?'+new URLSearchParams({root:'input',path:val});
    const show=button('',()=>{
      const body=modal(title),full=el(kind==='image'?'img':'video',undefined,'preview'),hint=el('p','','hint');
      full.src=view(val);if(kind==='video'){full.controls=true;full.playsInline=true;full.poster=poster}else full.alt=filename;
      full.onerror=()=>{hint.textContent='이 파일을 브라우저에서 열 수 없습니다.'};
      body.append(full,el('p',filename,'preview-name'),hint);
    });
    show.className='selected-media';show.setAttribute('aria-label',filename+' '+(kind==='video'?'재생':'크게 보기'));
    const tile=el('span',undefined,'selected-tile'), i=el('img',undefined,'thumb');i.alt='';i.src=poster;
    i.onerror=()=>{if(kind==='image'&&i.getAttribute('src')!==view(val)){i.src=view(val);return}
      i.replaceWith(el('span','미리보기 없음','tile-error'))};
    tile.append(i);const info=el('span',undefined,'selected-info');info.append(el('span',filename,'file-name'),
      el('span',kind==='video'?'▶ 영상 재생':'이미지 크게 보기','selected-action'));show.append(tile,info);box.append(show);
  }
  const label=el('label','아이폰에서 선택','upload'), file=el('input');file.type='file';file.accept=kind==='image'?'image/*':'video/*';file.setAttribute('aria-label',title+' 업로드');label.append(file);
  file.disabled=pending;
  async function receive(request){
    if(filesPending.has(token))return;filesPending.add(token);refreshMedia(owner,name);message('');
    try{const choice=await request();selectMedia(owner,name,choice.value,choice.label)}
    catch(e){if(mode===owner)message(e.message)}finally{filesPending.delete(token);refreshMedia(owner,name)}
  }
  file.onchange=()=>{const f=file.files[0];if(!f)return;return receive(async()=>{let source=f;
      if(kind==='image'&&(/\.hei[cf]$/i.test(f.name)||/hei[cf]/i.test(f.type))){
        const img=new Image(),url=URL.createObjectURL(f);try{img.src=url;await img.decode();const canvas=document.createElement('canvas');canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;canvas.getContext('2d').drawImage(img,0,0);const blob=await new Promise(ok=>canvas.toBlob(ok,'image/jpeg',.97));if(!blob)throw Error();source=new File([blob],f.name.replace(/\.[^.]+$/,'')+'.jpg',{type:'image/jpeg'})}
        catch{throw Error('이 사진을 읽을 수 없습니다. 사진 앱에서 JPEG로 내보낸 뒤 선택하세요.')}finally{URL.revokeObjectURL(url)}
      }
      const form=new FormData();form.append('image',source);const data=await api('/upload/image',{method:'POST',body:form});
      return {value:[data.subfolder,data.name].filter(Boolean).join('/'),label:f.name};
  })};
  const latest=button('마지막 생성 '+what+' 가져오기',()=>receive(async()=>{
    const [path]=await api('/mobile/library?'+new URLSearchParams({kind,area:'output'}));
    if(!path)throw Error('생성 결과 폴더에 '+what+' 파일이 없습니다.');
    const chosen=await post('/mobile/import-media',{root:'output',path});
    return {value:chosen.name,label:path.split('/').pop()};
  }));
  const writerFirst=owner==='writer'&&name==='image'&&drafts.writer.wmode==='I2VA';
  if(writerFirst||(owner==='extend'&&name==='manual')){
    const fromVideo=button('영상 생성 탭의 첫 이미지 가져오기',()=>receive(async()=>{
      const source=selectedSource(drafts.video,'image','lastFirstFrame');
      if(!source)throw Error('영상 생성 탭에서 첫 프레임 이미지를 먼저 선택하세요.');
      const response=await fetch(view(source.value),{method:'HEAD',cache:'no-store'});
      if(!response.ok)throw Error('첫 프레임 파일을 열 수 없습니다. 영상 생성 탭에서 이미지를 다시 선택하세요.');
      return source;
    }));
    fromVideo.className='last-media';row.append(fromVideo);
  }else latest.className='last-media';
  if(writerFirst){
    const fromExtend=button('이어가기 탭의 시작 이미지 가져오기',()=>receive(async()=>{
      const d=drafts.extend;
      if(d?.restore==='2'){
        const source=selectedSource(d,'manual','lastManualFrame');
        if(!source)throw Error('이어가기 탭에서 첫 프레임 PNG를 먼저 선택하세요.');
        const response=await fetch(view(source.value),{method:'HEAD',cache:'no-store'});
        if(!response.ok)throw Error('이어가기 탭에서 첫 프레임 PNG를 다시 선택하세요.');
        return source;
      }
      const source=selectedSource(d,'video','lastSourceVideo');
      if(!source)throw Error('이어가기 탭에서 이어갈 원본 영상을 먼저 선택하세요.');
      const frame=await post('/mobile/continuation-frame',{video:source.value});
      return {value:frame.name,label:source.label+' · 마지막 프레임'};
    }));
    row.append(fromExtend);
  }
  row.append(latest,label,button('PC에서 선택',()=>library(name,kind,title)));
  if(activeProject?.id)row.append(button('프로젝트에서',()=>library(name,kind,title,false,{preferProject:true})));
  if(val)row.append(button('비우기',()=>{selectMedia(owner,name,'','');refreshMedia(owner,name)}));
  if(pending){for(const b of row.querySelectorAll('button'))b.disabled=true;const status=el('span','파일을 가져오는 중…','hint');status.setAttribute('role','status');row.append(status)}
  box.append(row);parent.append(box);
}
const pair=p=>{const row=el('div',undefined,'pair');p.append(row);return row};
const adv=p=>{const d=el('details');d.append(el('summary','상세 설정'));p.append(d);return d};
const select=(p,k,l,items,refresh=false)=>field(p,k,l,'select',{items,refresh});
const num=(p,k,l,min,max,step=1)=>field(p,k,l,'number',{min,max,step,required:true});
const speed=p=>select(p,'speed','생성 품질',[['0','Turbo · 8스텝'],['1','기본 · 20스텝']]);
function canvasSize(ratioLabel,megapixels,grid=8){
  const [rw,rh]=String(ratioLabel||'1:1').split(' ')[0].split(':').map(Number);
  const pixels=Math.trunc(Number(megapixels)*1e6);
  const snap=side=>{const v=side/grid,lo=Math.floor(v);return grid*(v-lo===0.5?lo+lo%2:Math.round(v))};
  return [snap(Math.sqrt(pixels*rw/rh)),snap(Math.sqrt(pixels*rh/rw))];
}
function canvasControls(p,d,{grid,sheetHint=false}={}){
  const labels={'1:1':'정사각','4:5':'세로 피드','3:4':'세로 사진','2:3':'세로 인물',
    '9:16':'릴스 · 쇼츠','16:9':'가로 영상','3:2':'가로 사진','4:3':'가로 사진','21:9':'울트라와이드'};
  const group=pair(p);
  const options=(imageRatios||[]).map(value=>{
    const ratio=value.split(' ')[0];
    return [value,ratio+' · '+(labels[ratio]??(value.includes('Portrait')?'세로':'가로'))];
  });
  const ratioInput=select(group,'canvasRatio','화면 비율',options.length?options:[[d.canvasRatio,d.canvasRatio]]);
  const sizes=[...new Set([0.5,0.75,1,1.5,2,2.1,2.36,3,4,4.19,Number(d.megapixels)])].sort((a,b)=>a-b);
  const mpInput=select(group,'megapixels','생성 해상도',sizes.map(mp=>[String(mp),mp+' MP']));
  const out=el('output',undefined,'hint');out.setAttribute('aria-live','polite');p.append(out);
  function preview(){
    const step=grid??configs.image?.graph?.[21]?.inputs?.divisible_by??8;
    const [w,h]=canvasSize(ratioInput.value,mpInput.value,step);
    out.textContent='생성 크기 '+w+' × '+h+' px · '+(w*h/1e6).toFixed(2)+' MP';
    if(sheetHint&&d.preset===presets[0]&&d.imageSheetQuality==='20+12스텝')
      out.textContent+=' → 시트 보정 후 '+(w*1.5)+' × '+(h*1.5)+' px';
  }
  ratioInput.addEventListener('input',preview);mpInput.addEventListener('input',preview);preview();
}
let samplingChoices;
function imageControls(parent){
  const details=adv(parent),summary=details.querySelector('summary'),box=el('div'),d=drafts.image;
  const isSheet=d.preset===presets[0]&&configs.image.graph[7].class_type==='KreaSheetKSampler';
  const describe=()=>{summary.textContent='모델·샘플링 설정 · '+(isSheet?d.imageSheetQuality:d.steps+'스텝')};
  describe();details.append(box);
  function render(options){
    box.replaceChildren();
    const {loader,sampling,clip,vae}=options;
    const choices=spec=>Array.isArray(spec[0])?spec[0]:spec[1].options;
    // This graph uses Krea's text encoder, Rebalance and Krea LoRAs.
    const models=choices(loader.unet_name).filter(path=>!/^(?:minimax[_-]h3|qwen[_-]image)/i.test(path.split(/[\\/]/).pop()));
    const model=select(box,'unet','디퓨전 모델 · Krea 2',models);
    const clipPicker=select(box,'clipName','CLIP · 텍스트 인코더',choices(clip.clip_name));
    clipPicker.oninput=clipPicker.onchange=()=>{
      try{localStorage.setItem(clipKey,clipPicker.value)}catch{}
      setDraft('clipName',clipPicker.value,'image');
    };
    select(box,'vaeName','VAE',choices(vae.vae_name));
    box.append(el('p','CLIP은 마지막 선택을 유지합니다. VAE와 샘플링 설정은 디퓨전 모델별로 기억합니다.','hint'));
    const row=pair(box);
    const steps=num(row,'steps','생성 스텝',sampling.steps[1].min,sampling.steps[1].max);
    steps.addEventListener('input',describe);
    num(row,'cfg','CFG',sampling.cfg[1].min,sampling.cfg[1].max,'any');
    select(box,'sampler','샘플러',choices(sampling.sampler_name));
    select(box,'scheduler','스케줄러',choices(sampling.scheduler));
    const other=pair(box);
    num(other,'denoise','디노이즈',sampling.denoise[1].min,sampling.denoise[1].max,'any');
    select(other,'weightDtype','가중치 정밀도',choices(loader.weight_dtype));
    if(isSheet){
      for(const name of ['steps','cfg','sampler','scheduler','denoise'])box.querySelector('[name='+name+']').closest('label').remove();
      row.remove();
    }
    for(const input of box.querySelectorAll('select'))input.required=true;
    model.oninput=null;
    model.onchange=()=>{
      const next=model.value,baseline=imageSamplingDefaults();
      d.modelSettings??={};
      d.modelSettings[d.unet]=Object.fromEntries(Object.keys(baseline).map(k=>[k,d[k]]));
      if(next!==configs.image.graph[1].inputs.unet_name)baseline.weightDtype='default';
      Object.assign(d,baseline,d.modelSettings[next],{unet:next,clipName:savedClip()||d.clipName});
      save();render(options);describe();box.querySelector('[name=unet]').focus({preventScroll:true});
    };
  }
  details.ontoggle=async()=>{
    if(!details.open||box.dataset.ready)return;
    box.textContent='PC 모델 목록을 불러오는 중…';
    try{
      samplingChoices??=Promise.all(['UNETLoader','KSampler','CLIPLoader','VAELoader'].map(type=>api('/object_info/'+type).then(data=>data[type].input.required)));
      const [loader,sampling,clip,vae]=await samplingChoices;
      if(!box.isConnected||mode!=='image')return;
      render({loader,sampling,clip,vae});box.dataset.ready='true';
    }catch(e){samplingChoices=null;box.textContent=e.message+' · 설정을 닫았다가 다시 열어 주세요.'}
  };
  seedControls(details);
}
function loraSlots(k,pov=false){
  if(k==='edit')return [];
  return k==='image'?[60,61,62,63]:k==='image_h3'?[10,11,12,13]:k==='extend'?[24,51,52,53]:pov?[33]:[14,15,16,17];
}
function imageEngineToggle(p){
  const box=el('div',undefined,'segments');
  const current=mode==='image_h3'?'h3':'krea2';
  for(const [value,title,target] of [['krea2','Krea 2','image'],['h3','H3','image_h3']]){
    const b=button(title,()=>{
      if(current===value)return;
      openMode(target,{imageEngine:value});
    });
    b.setAttribute('aria-pressed',String(current===value));
    box.append(b);
  }
  p.append(box);
}
function writerBackendControls(p,d,{showPresets=true,showBackend=true,hint}={}){
  d.writerBackend=normalizeWriterBackend(d);
  d.writingStyle=d.writingStyle==='enriched'?'enriched':'faithful';
  d.imagePreset=normalizeImageWriterPreset(d);
  if(showBackend)segment(p,'writerBackend',[['qwen','QwenVL'],['gemma4','Gemma4']]);
  segment(p,'writingStyle',[['faithful','담백'],['enriched','풍성 보충']]);
  if(showPresets)select(p,'imagePreset','작성 프리셋',IMAGE_WRITER_PRESETS,true);
  p.append(el('p',hint||(d.writerBackend==='gemma4'
    ?'Gemma4가 첨부 참조·프리셋을 반영해 영문으로 작성합니다.'
    :'QwenVL이 로컬에서 한→영 작성합니다(Krea 이미지와 같은 경로).'),'hint'));
}
function writerRefControls(p,d,owner='writer'){
  const max=refMaxFor(owner),count=imageRefCount(d,max);
  refSlotBar(p,owner,{min:1,max,label:'참조 칸'});
  for(let i=1;i<=count;i++)media(p,imageRefKey(i),'참조 '+i,'image',i);
  p.append(el('p','이미지 생성 탭과 같이 참조를 붙입니다. 빈 칸은 무시하고, 채운 순서대로 작성에 넣습니다.','hint'));
}
function writerRefNotes(d,owner='writer'){
  const notes=[],max=refMaxFor(owner),count=imageRefCount(d,max);
  for(let i=1;i<=count;i++){
    const key=imageRefKey(i),file=d[key];
    if(!file)continue;
    notes.push('Reference photo '+i+' · '+(d[key+'SelectedFile']?.label||file.split('/').pop()));
  }
  return notes;
}
function guidedWriterBrief(d,owner){
  const brief=need((d.prompt||'').trim(),owner==='edit'?'편집 지시':'장면 설명');
  let notes=[];
  if(owner==='image_h3'){
    syncH3PhotoPreset(d);
    if(d.branch!=='text')notes=imageH3PictureNotes(d);
  }else if(owner==='edit'){
    if(d.image)notes.push('Edit target · '+(d.imageSelectedFile?.label||d.image.split('/').pop()));
    filledEditExtraRefs(d).forEach((ref,idx)=>{
      notes.push('Reference '+(idx+2)+' · '+(d[ref.key+'SelectedFile']?.label||ref.file.split('/').pop()));
    });
  }else if(owner==='image'){
    filledKreaRefs(d).forEach((file,idx)=>notes.push('Reference photo '+(idx+1)+' · '+file.split('/').pop()));
  }else notes=writerRefNotes(d,'writer');
  const presetNote=owner==='image_h3'
    ?h3PhotoPresetPromptNote(d)
    :(IMAGE_WRITER_PRESET_NOTES[normalizeImageWriterPreset(d)]||'');
  return [brief,presetNote,notes.length?('첨부 참조:\n'+notes.join('\n')):''].filter(Boolean).join('\n\n');
}
function editEngineToggle(p){
  const box=el('div',undefined,'segments');
  for(const [value,title] of [['krea2','Krea 2'],['qwen','Qwen 2.1'],['h3','H3']]){
    const b=button(title,()=>{
      if(editEngine()===value)return;
      stored.editEngine=value;save();
      openMode('edit');
    });
    b.setAttribute('aria-pressed',String(editEngine()===value));
    box.append(b);
  }
  p.append(box);
  p.append(el('p','메뉴에서 엔진만 바꾸면 설정만 바뀝니다. 모델 해제는 이 편집 작업이 실제로 시작될 때 합니다. 기본 · Krea2 Turbo 10/CFG1 · Qwen 8/CFG1 · H3 6/CFG1.','hint'));
}
function imageH3PictureNotes(d){
  const notes=[];
  if(d.sheet)notes.push('<Picture 1> = 캐릭터 시트 · '+(d.sheetSelectedFile?.label||d.sheet.split('/').pop()));
  // Submitted Pictures are packed: empty UI slots are skipped, so notes use packed indices.
  filledH3ExtraRefs(d).forEach((ref,idx)=>{
    const picture=idx+2;
    notes.push('<Picture '+picture+'> = 추가 참조 · '+(d[ref.key+'SelectedFile']?.label||ref.file.split('/').pop()));
  });
  return notes;
}
function imageH3Controls(p,d){
  d.branch=d.branch==='text'?'text':'ref';
  syncH3PhotoPreset(d);
  segment(p,'branch',[['text','글로 장면 묘사'],['ref','시트·참조로 생성']]);
  if(d.branch==='text'){
    p.append(el('p','참조 이미지 없이 텍스트만으로 H3 이미지를 생성합니다(Krea 「글로 장면 묘사」와 같은 경로). 해상도는 아래 비율·메가픽셀을 씁니다.','hint'));
    // Sheet→scene needs a sheet; nudge text mode toward none/pov/iphone.
    if(d.preset===presets[1]){d.preset=presets[4];syncH3PhotoPreset(d);setDraft('preset',d.preset,'image_h3');setDraft('imagePreset',d.imagePreset,'image_h3')}
  }else{
    media(p,'sheet','캐릭터 시트 · Picture 1','image');
    p.append(el('p','시트를 MiniMaxH3ImageConditioning의 <Picture 1>로 넣습니다. 얼굴 클로즈업·전신 앞·뒤를 읽고 시트 배치는 버립니다. 텍스트 인코더는 16GB VRAM 보호를 위해 CPU에서 실행합니다.','hint'));
    const max=refMaxFor('image_h3'),count=imageRefCount(d,max);
    refSlotBar(p,'image_h3',{min:1,max,label:'참조 칸'});
    for(let i=2;i<=count;i++)media(p,imageRefKey(i-1),'참조 '+i+' · Picture 후보','image',i);
    p.append(el('p','「참조 칸 추가」로 최대 '+max+'장(시트 포함)까지 늘립니다. 비운 칸은 빼고, 채운 순서대로 <Picture 2>…에 붙습니다.','hint'));
  }
  select(p,'preset','사진 프리셋',h3PhotoPresets.map((v,i)=>[v,h3PhotoShort[i]]),true);
  if(d.branch==='ref'&&d.preset===presets[1])p.append(el('p','시트 PNG를 Picture 1에 넣고, 장면 설명에 새 행동·배경을 적으세요. 시트 배치는 버리고 한 장짜리 장면으로 그립니다.','hint'));
  if(d.preset===presets[2])p.append(el('p','촬영자 눈높이 1인칭. 손·팔·전방만 묘사하고 촬영자 얼굴/전신은 넣지 마세요.','hint'));
  if(d.preset===presets[3])p.append(el('p','아이폰 핸드헬드 일상 스냅. 온카메라 플래시·딱딱한 그림자·살짝 과노출을 허용합니다.','hint'));
  if(d.branch==='text'&&d.preset===presets[1])
    p.append(el('p','텍스트 전용에서는 시트 프리셋 대신 「없음」·POV·아이폰을 쓰세요.','hint'));
  field(p,'prompt','장면 설명','area',{required:true,placeholder:d.branch==='text'
    ?'누가 무엇을 하는지 글로만 적으세요.'
    :(d.preset===presets[2]?'앞에서 보이는 장면과 손·동작을 적으세요.':'누가 무엇을 하는지. 작성기를 켜면 사진 프리셋·첨부 참조를 반영해 영문으로 정리합니다.')});
  if(d.branch==='ref'&&!d.prompt)d.prompt=H3_SHEET_PROMPT;
  if(d.branch==='text'&&d.prompt===H3_SHEET_PROMPT){d.prompt='';setDraft('prompt','','image_h3')}
  canvasControls(p,d,{grid:32});
  const writer=el('label',undefined,'writer-option'),writerOn=el('input');
  writerOn.type='checkbox';writerOn.name='queueWriter';writerOn.checked=!!d.queueWriter;
  writer.append(writerOn,el('span','프롬프트 작성 후 생성'));p.append(writer);
  writerOn.onchange=()=>{setDraft('queueWriter',writerOn.checked,'image_h3');draw();p.querySelector('[name=queueWriter]')?.focus({preventScroll:true})};
  if(writerOn.checked){
    d.autoVram??='on';
    syncH3PhotoPreset(d);
    // Photo preset is the UX source of truth — hide duplicate writer preset picker.
    writerBackendControls(p,d,{showPresets:false,hint:normalizeWriterBackend(d)==='gemma4'
      ?(d.branch==='text'?'시작 순서가 되면 Gemma4가 텍스트만으로 영문 프롬프트를 작성합니다.':'시작 순서가 되면 사진 프리셋·첨부 시트로 Gemma4가 작성합니다.')
      :(d.branch==='text'?'시작 순서가 되면 QwenVL이 텍스트만으로 영문 프롬프트를 작성합니다.':'시작 순서가 되면 사진 프리셋·첨부 시트로 QwenVL이 작성합니다.')});
    if(d.branch==='ref'){
      const notes=imageH3PictureNotes(d);
      if(notes.length)p.append(el('p',notes.join(' · '),'hint'));
    }
  }
  const a=adv(p);
  if(writerOn.checked)select(a,'autoVram','작성 직전 VRAM 비우기',[['on','켬'],['off','끔']]);
  const label=el('label',undefined,'writer-option'),check=el('input');
  check.type='checkbox';check.name='useVaeRef';check.checked=d.useVaeRef!==false;
  label.append(check,el('span','VAE 참조 고정 · 정체성 강화'));a.append(label);
  check.onchange=()=>setDraft('useVaeRef',check.checked);
  seedControls(a);
  num(a,'steps','스텝',1,40,1);num(a,'cfg','CFG',0,8,.05);
  select(a,'sampler','샘플러',['euler','euler_ancestral','dpmpp_2m']);
  select(a,'scheduler','스케줄러',['simple','normal','sgm_uniform','karras']);
  field(a,'unet','UNET 파일','text');
  field(a,'clipName','CLIP 파일','text');
  field(a,'vaeName','VAE 파일','text');
}
function editExtraRefControls(p,d){
  const eng=editEngine(),max=refMaxFor('edit'),count=imageRefCount(d,max);
  if(eng==='krea2'&&!d.person&&d.image2){d.person=d.image2;d.personSelectedFile=d.image2SelectedFile}
  refSlotBar(p,'edit',{min:1,max,label:'참조 칸'});
  if(eng==='krea2'){
    if(count>=2)media(p,'person','추가 참조 · 인물','image',2);
    p.append(el('p','편집 대상 1장 + 추가 참조 최대 1장(합계 '+max+'). 두 장을 쓰면 위=장면·아래=인물. 빈 칸은 무시합니다.','hint'));
    return;
  }
  for(let slot=2;slot<=count;slot++)media(p,imageRefKey(slot),'추가 참조 · '+(eng==='h3'?('<Picture '+slot+'>'):('image_'+slot)),'image',slot);
  p.append(el('p','편집 대상이 1번입니다. 「참조 칸 추가」로 최대 '+max+'장까지 붙입니다. 빈 칸은 빼고 채운 순서대로 이어 붙습니다.','hint'));
}
function editControls(p,d){
  editEngineToggle(p);
  media(p,'image','편집할 이미지 · 1번','image');
  editExtraRefControls(p,d);
  if(editEngine()==='qwen'){
    editPromptField(p,d);
    p.append(el('p','Qwen 2.1 Image Edit · 원본을 image_1로 넣고 추가 참조는 image_2…. 기본 8스텝 · CFG 1 · resolution 0(원본 크기).','hint'));
    const sample=pair(p);num(sample,'steps','스텝',1,40,1);num(sample,'cfg','CFG',0,8,.1);
    const a=adv(p);
    num(a,'resolution','참조 해상도 · 0=원본',0,2048,32);
    select(a,'sampler','샘플러',['euler','euler_ancestral','dpmpp_2m']);
    select(a,'scheduler','스케줄러',['simple','normal','sgm_uniform','karras']);
    seedControls(a);
    return;
  }
  if(editEngine()==='h3'){
    editPromptField(p,d);
    p.append(el('p','MiniMax H3 Image Edit · 짧은 지시는 자동으로 Edit <Picture 1> 형식으로 붙습니다. 추가 참조는 <Picture 2>…. 기본 6스텝 · CFG 1 · 원본 크기.','hint'));
    const sample=pair(p);num(sample,'steps','스텝',1,40,1);num(sample,'cfg','CFG',0,8,.1);
    const a=adv(p);
    const label=el('label',undefined,'writer-option'),check=el('input');
    check.type='checkbox';check.name='useVaeRef';check.checked=d.useVaeRef!==false;
    label.append(check,el('span','VAE 참조 고정 · 정체성 강화'));a.append(label);
    check.onchange=()=>setDraft('useVaeRef',check.checked);
    select(a,'sampler','샘플러',['euler','euler_ancestral','dpmpp_2m']);
    select(a,'scheduler','스케줄러',['simple','normal','sgm_uniform','karras']);
    seedControls(a);
    return;
  }
  select(p,'version','Edit LoRA 버전',[['1.2','Identity Edit 1.2'],['2.0','Identity / General Edit 2.0']],true);
  if(d.version==='2.0')select(p,'task','2.0 작업 종류',[['identity','Identity · 인물 유지 재배치'],['general','General · 지시 편집']],true);
  else d.task='identity';
  select(p,'recipe','샘플링 레시피',[['turbo','Turbo · 10스텝 · CFG 1'],['raw','Raw · 20스텝 · CFG 3 (삭제·대량 변경)']],true);
  const sample=pair(p);
  num(sample,'steps','스텝',1,40,1);
  num(sample,'cfg','CFG',0,8,.1);
  p.append(el('p','이미지 탭 Turbo와 맞춰 기본 10스텝/CFG1. 삭제·큰 제거는 Raw 20/CFG3. 레시피를 고르면 스텝·CFG가 맞춰지고, 아래에서 직접 바꿔도 됩니다.','hint'));
  editPromptField(p,d);
  p.append(el('p','가이드: 전신이면 신발·자세까지 쓰고, 옷은 무엇을 입을지/벗을지 명시하세요. 빛은 “어디를 비추는지”로 적습니다. 한 번에 LoRA 하나만 씁니다(둘 다 1.0이면 깨집니다).','hint'));
  d.ratioMode??='auto';
  d.canvasRatio=migrateEditRatio(d.canvasRatio,editRatios);
  select(p,'ratioMode','출력 비율 방식',[['auto','1번 사진 비율 유지 · 자동'],['fixed','직접 선택']],true);
  const row=pair(p);
  if(d.ratioMode==='fixed'){
    const labels={'1:1':'정사각','2:3':'세로 사진','3:2':'가로 사진','3:4':'세로 표준','4:3':'가로 표준',
      '9:16':'세로 와이드','16:9':'가로 와이드','21:9':'울트라와이드'};
    const options=(editRatios||[]).map(value=>{
      const ratio=value.split(' ')[0];
      return [value,ratio+' · '+(labels[ratio]||value)];
    });
    select(row,'canvasRatio','출력 비율',options.length?options:[[d.canvasRatio,d.canvasRatio]]);
  }else{
    const note=el('p','','hint');note.setAttribute('role','status');
    note.textContent=d.image?'1번 사진 픽셀 비율에 가장 가까운 허용 값으로 맞춥니다.':'1번 사진을 선택하면 그 비율을 따릅니다.';
    p.append(note);
    if(d.image&&editRatios?.length){
      measureImageSize(d.image).then(size=>{
        if(!note.isConnected)return;
        const matched=closestEditRatio(size.width,size.height,editRatios);
        drafts.edit.canvasRatio=matched;save();
        note.textContent='감지 '+size.width+'×'+size.height+' → '+matched;
      }).catch(err=>{if(note.isConnected)note.textContent=err.message});
    }
  }
  num(row,'megapixels','메가픽셀',.1,2,.05);
  p.append(el('p','≤2MP 권장. ResolutionSelector 허용 라벨만 사용합니다(예: 9:16 (Portrait Widescreen)).','hint'));
  const a=adv(p);
  num(a,'grounding_px','grounding_px',0,1536,64);
  num(a,'ref_boost','ref_boost',0,20,.1);
  num(a,'ref_boost_a','ref_boost_a · 장면',0,20,.1);
  select(a,'fit_mode','fit_mode',[['fit','fit · 권장'],['crop (legacy)','crop (legacy) · v1/v1.1']]);
  select(a,'ref_position','ref_position · 마지막 참조',editPositions);
  select(a,'ref_position_a','ref_position_a · 첫 참조',editPositions);
  num(a,'loraStrength','Edit LoRA 강도',0,1.5,.05);
  select(a,'sampler','샘플러',['euler','euler_ancestral','dpmpp_2m']);
  select(a,'scheduler','스케줄러',['simple','normal','sgm_uniform','karras']);
  seedControls(a);
  const apply=button('가이드 기본값 적용',()=>{
    Object.assign(drafts.edit,editGuideDefaults(drafts.edit));save();draw();
  });
  a.append(apply,el('p','사용 LoRA 파일: '+editLoraName(d),'hint'));
  for(const name of ['version','task','recipe']){
    const control=p.querySelector('[name="'+name+'"]');
    if(control)control.addEventListener('change',()=>{
      if(name==='version'&&drafts.edit.version!=='2.0')drafts.edit.task='identity';
      Object.assign(drafts.edit,editGuideDefaults(drafts.edit));save();draw();
    });
  }
}

let sheetRequest=0;
async function refreshSheetLibrary(){
  const host=document.querySelector('#continuation-sheets'),d=drafts.extend,seq=++sheetRequest;
  if(mode!=='extend'||!host||d.withoutSheet)return;
  try{
    const data=await api('/h3-continuation/sheets?'+new URLSearchParams({video:d.video||'',person:String(d.person||0),quality:d.sheetQuality||'20스텝',method:d.sheetMethod||'한 장으로 생성'}));
    if(seq!==sheetRequest||!host.isConnected)return;
    host.replaceChildren();
    const pair=data.pair??(Number(d.person)===-3);
    for(const key of (pair?['sheet','sheetB']:['sheet'])){
    const match=key==='sheet'?data.matched:data.second_matched;
    const label=el('label',undefined,'field'),picker=el('select');picker.name=key==='sheet'?'savedSheet':'savedSheetB';
    picker.add(new Option(match?'자동 · 이 영상에 연결된 시트':'자동 · 영상에서 시트 만들기',''));
    if(configs.extend.graph[56])picker.add(new Option(redrawPortrait,redrawPortrait));
    if(configs.extend.graph[74])picker.add(new Option(newSheet,newSheet));
    for(const file of new Set([...data.sheets,...(d[key]&&![redrawPortrait,newSheet].includes(d[key])?[d[key]]:[])]))picker.add(new Option(file.split('/').pop(),file));
    picker.value=d[key]||'';label.append(el('span',pair?(key==='sheet'?'왼쪽 인물 시트':'오른쪽 인물 시트'):'보관한 캐릭터 시트'),picker);host.append(label);
    picker.onchange=()=>{selectMedia('extend',key,picker.value,picker.selectedOptions[0].text);refreshMedia('extend',key)};
    if(match&&!d[key]){
      const img=el('img',undefined,'thumb');img.alt='이 영상에 연결된 시트';img.src=view(match);
      host.append(img,el('span',match.split('/').pop(),'hint'));
    }
    }
    media(host,'sheet',pair?'왼쪽 인물 시트 직접 선택':'캐릭터 시트 직접 선택 · 선택 사항','image');
    if(pair)media(host,'sheetB','오른쪽 인물 시트 직접 선택','image');
  }catch(e){if(seq===sheetRequest&&host.isConnected)host.textContent=e.message}
}

function sheetFramingHint(method){
  return method==='세 시점 따로 생성'?'정면은 목 아래부터, 뒷모습은 머리부터 보입니다. 앞뒤 몸 크기와 발 높이를 맞춥니다.':'얼굴 클로즈업과 머리부터 발끝까지의 정면·뒷모습을 한 장에 그립니다. 두 전신은 같은 크기로 맞춥니다.';
}
function continuationReferences(p,d){
  const label=el('label',undefined,'field'),off=el('input');off.type='checkbox';off.name='withoutSheet';
  off.checked=Boolean(d.withoutSheet);label.append(el('span','캐릭터 시트 없이 생성'),off);p.append(label);
  off.onchange=()=>{setDraft('withoutSheet',off.checked);draw()};
  if(!d.withoutSheet){
    if(configs.extend.graph[201])p.append(el('p','새 시트는 마지막 장면부터 5초씩 거슬러 봅니다. 두 사람은 마지막으로 함께 보인 장면에서 좌우를 정하고, 각자 얼굴이 가장 선명한 컷과 허리까지 보이는 가장 최근 의상 컷을 고릅니다.','hint'));
    const person=select(p,'person','영상 인물 선택',subjects);
    p.append(el('p','자동은 두 명이면 왼쪽·오른쪽 두 사람 모두, 한 명이면 중앙 인물의 시트를 사용합니다. 시트가 없는 인물은 새로 만듭니다.','hint'));
    person.addEventListener('change',()=>{for(const key of ['sheet','sheetB']){d[key]='';delete d[key+'SelectedFile']}save();draw()});
    if(configs.extend.graph[74]){
      if(configs.extend.graph[101]){
        const method=select(p,'sheetMethod','시트 생성 방식',['한 장으로 생성','세 시점 따로 생성']);
        const hint=el('p',sheetFramingHint(method.value),'hint');p.append(hint);
        method.addEventListener('change',()=>{hint.textContent=sheetFramingHint(method.value);refreshSheetLibrary()});
      }
      const quality=select(p,'sheetQuality','캐릭터 시트 생성 품질',['20스텝','20+12스텝']);
      quality.addEventListener('change',refreshSheetLibrary);
    }
    const picker=el('div');picker.id='continuation-sheets';p.append(picker);refreshSheetLibrary();
  }
  media(p,'background','배경 참조 · 선택 사항','image');
}
let strengthLimits;
function showLoras(parent,k){
  const details=el('details'),box=el('div');details.className='lora-editor';
  details.append(el('summary','LoRA 파일과 강도'),box);parent.append(details);
  const d=drafts[k],ids=loraSlots(k,k==='video'&&d.branch==='ref'&&d.pov==='on');
  details.ontoggle=async()=>{if(!details.open||box.dataset.state)return;
    box.dataset.state='loading';box.textContent='LoRA 목록을 불러오는 중…';
    try{if(!loras.length){
        const inputs=(await api('/object_info/LoraLoaderModelOnly')).LoraLoaderModelOnly.input.required;
        loras=Array.isArray(inputs.lora_name[0])?inputs.lora_name[0]:inputs.lora_name[1].options;
        strengthLimits=inputs.strength_model[1];
      }
      if(!box.isConnected||k!==mode)return;
      box.replaceChildren();
      for(const [j,id] of ids.entries()){const n=configs[k].graph[id].inputs;
        const name='lora'+id,key='strength'+id,label=id===33?'POV LoRA':'LoRA '+(j+1);
        d[name]??=n.lora_name;d[key]??=n.strength_model;
        select(box,name,label,[...new Set([d[name],...loras])]);
        const row=el('div',undefined,'lora-weight'),slider=el('input'),number=el('input');
        slider.type='range';slider.min='0.1';slider.max='1';slider.step='0.1';slider.value=d[key];
        slider.setAttribute('aria-label',label+' 가중치 슬라이더');
        number.type='number';number.name=key;number.min=strengthLimits.min;number.max=strengthLimits.max;
        number.step='any';number.required=true;number.value=d[key];number.setAttribute('aria-label',label+' 가중치 직접 입력');
        number.onfocus=()=>number.select();
        number.oninput=()=>{if(number.validity.valid){setDraft(key,number.valueAsNumber,k);slider.value=number.value}};
        slider.oninput=()=>{number.value=slider.value;setDraft(key,Number(slider.value),k)};
        slider.onpointerup=()=>{if(number.value!==slider.value)slider.oninput()};
        row.append(el('span','가중치'),slider,number);box.append(row);
      }
    }catch(e){delete box.dataset.state;box.textContent=e.message+' · 닫았다가 다시 열어 주세요.'}};
}
function seedControls(p){
  const d=drafts[mode];d.seedPolicy??=mode==='video'?'random':'fixed';
  select(p,'seedPolicy','시드 방식',[['fixed','지정한 시드'],['random','생성할 때마다 변경']]);
  num(p,'seed','지정 시드',0,Number.MAX_SAFE_INTEGER);
}
function imageRuleId(d){return (d.branch==='0'?32:34)+Number(d.instructionMode)}
function imagePromptControls(p,d){
  const textMode=d.branch==='0',id=imageRuleId(d);
  segment(p,'branch',[['0','글로 장면 묘사'],['1','참조 사진을 보고 묘사']]);
  if(!textMode){
    const max=refMaxFor('image'),count=imageRefCount(d,max);
    refSlotBar(p,'image',{min:1,max,label:'참조 칸'});
    for(let i=1;i<=count;i++)media(p,imageRefKey(i),'참조 '+i,'image',i);
    p.append(el('p','기존 캐릭터 시트도 여기 참조 사진으로 넣습니다(별도 시트 칸 없음). 얼굴은 클로즈업·몸은 전신 칸을 읽고 시트 배치는 버립니다.',
    'hint'));
    p.append(el('p','지칭 예: 「1번 사진」「사진 2」「photo 1」(영문 프롬프트는 Reference photo 1). 채운 칸만 순서대로 전송 · 상한 '+max+'장.',
    'hint'));
  }
  const row=pair(p);
  select(row,'preset','사진 프리셋 · #64',presets.map((v,i)=>[v,presetShort[i]]),true);
  select(row,'instructionMode','작성 지침 · #29',[['0','Safe'],['1','Mature']],true);
  if(d.preset===presets[1])p.append(el('p','시트 PNG를 참조 사진에 넣고, 장면 설명에 새 행동·배경을 적으세요. 시트 배치는 버리고 한 장짜리 장면으로 그립니다.','hint'));
  if(d.preset===presets[0]&&configs.image.graph[7].class_type==='KreaSheetKSampler'){
    select(p,'imageSheetMethod','시트 생성 방식',['한 장으로 생성','세 시점 따로 생성'],true);
    select(p,'imageSheetQuality','캐릭터 시트 생성 품질',['20스텝','20+12스텝'],true);
    p.append(el('p',sheetFramingHint(d.imageSheetMethod),'hint'));
    p.append(el('p','이 프리셋은 새 캐릭터 시트를 그립니다. 참조에 시트를 넣으면 정체성만 읽고 레이아웃은 다시 만듭니다.',
    'hint'));
  }
  field(p,'prompt','장면 설명 · 자연스럽게 구체화','area',{placeholder:'예: 퇴근길 지하철에 앉아 있다. 지친 표정과 어깨 자세는 자연스럽게.'});
  field(p,'fixedConditions','고정 조건 · 의미 그대로 유지','area',{placeholder:'예: 흰 셔츠. 오른쪽 다리를 왼쪽 위에 꼰다. 카메라를 보지 않는다.'});
  writerBackendControls(p,d,{hint:normalizeWriterBackend(d)==='gemma4'
    ?'Gemma4가 참조·프리셋으로 영문을 만든 뒤 Krea 그래프에 넣습니다.'
    :'그래프 안 QwenVL이 한→영 작성합니다(기존 Krea 경로).'});
  const ruleLabel=(d.instructionMode==='0'?'Safe':'Mature')+' Instruction · #'+id;
  const editor=el('details');editor.append(el('summary',ruleLabel+' 편집'));p.append(editor);
  const rule=field(editor,'rule'+id,ruleLabel,'area');
  editor.append(button('PC에 저장된 지침으로 복원',()=>{
    const original=configs.image.graph[id].inputs.value;setDraft('rule'+id,original);rule.value=original;
  }));
  const preview=button('영문 프롬프트만 미리보기',()=>submitStudio(true));
  preview.disabled=locked.has('image')||Array.from(filesPending).some(key=>key.startsWith('image:'));p.append(preview);
  if(d.english)p.append(el('p','최근 영문 정리 · '+d.english,'written'));
}
function draw(){
  const p=$('#fields'),d=drafts[mode];p.replaceChildren();const k=mode;
  if(isImageMode(k))imageEngineToggle(p);
  if(k==='image')imagePromptControls(p,d);
  if(k==='image_h3')imageH3Controls(p,d);
  if(k==='edit')editControls(p,d);
  if(k==='video')segment(p,'branch',[['ref','이미지로 시작'],['text','텍스트로 시작']]);
  if(k==='video'&&d.branch==='ref'){
    d.frameUse||='first';
    select(p,'frameUse','참조 사진',[['first','이전 사진'],['last','이후 사진'],['both','이전 + 이후']],true);
    if(d.frameUse!=='last')media(p,'image','이전 사진','image');
    if(d.frameUse==='last'||d.frameUse==='both')media(p,'last','이후 사진','image');
    const sheetLabel=el('label',undefined,'writer-option'),sheetOn=el('input');sheetOn.type='checkbox';sheetOn.name='useSheet';
    sheetOn.checked=!!d.useSheet;sheetLabel.append(sheetOn,el('span','캐릭터 시트로 인물 고정'));p.append(sheetLabel);
    sheetOn.onchange=()=>{setDraft('useSheet',sheetOn.checked,k);draw();p.querySelector('[name=useSheet]')?.focus({preventScroll:true})};
    if(d.useSheet){
      media(p,'sheet','캐릭터 시트','image');
      select(p,'sheetMethod','시트 생성 방식',['한 장으로 생성','세 시점 따로 생성'],true);
      select(p,'sheetQuality','캐릭터 시트 생성 품질',['20스텝','20+12스텝'],true);
      p.append(el('p',sheetFramingHint(d.sheetMethod||'한 장으로 생성'),'hint'));
      p.append(el('p','이미지 탭의 「캐릭터 시트 · 얼굴 / 전신 앞 / 전신 뒤」와 같은 방식입니다. 시트가 없으면 이미지 탭에서 만든 뒤 여기서 고르세요.','hint'));
      p.append(button('이미지 탭에서 시트 만들기',async()=>{
        await openMode('image',{imageEngine:'krea2'});
        Object.assign(drafts.image,{preset:presets[0],branch:'1',imageSheetMethod:d.sheetMethod||'한 장으로 생성',imageSheetQuality:d.sheetQuality||'20스텝'});
        if(d.image)selectMedia('image','image',d.image,d.imageSelectedFile?.label||d.image.split('/').pop());
        save();draw();message('캐릭터 시트 프리셋을 열었습니다. 생성 후 결과에서 「영상 생성에 사용」또는 이 탭의 시트 칸에 넣으세요.');
      }));
    }
  }
  if(k==='extend'){media(p,'video','이어갈 원본 영상','video');continuationReferences(p,d);if(d.restore==='2')media(p,'manual','첫 프레임 PNG','image')}
  if(k==='tools'){
    projectControls(p);
    p.append(el('p','Face Fix · 완성된 H3 클립의 작은·먼 얼굴을 다시 그려 붙입니다. 얼굴 사진 또는 캐릭터 시트가 필요합니다.','hint'));
    media(p,'video','고칠 영상','video');
    media(p,'sheet','얼굴 / 캐릭터 시트','image',1);
    const count=imageRefCount(d,REF_MAX.tools);
    for(let picture=2;picture<=count;picture++){
      const key=imageRefKey(picture-1);
      media(p,key,'추가 얼굴 / 시트 '+picture,'image',picture);
    }
    refSlotBar(p,'tools',{min:1,max:REF_MAX.tools,label:'얼굴·시트 칸'});
    const a=adv(p);
    select(a,'faceSelect','추적할 얼굴',[['largest_face','가장 큰 얼굴'],['smallest_face','가장 작은 얼굴'],['left_most','왼쪽'],['right_most','오른쪽']]);
    num(a,'faceIndex','얼굴 번호 · 0부터',0,8,1);
    select(a,'identityTrack','얼굴 정체성 추적',[['on','켬 · 시트와 맞춤'],['off','끔 · 크기만']]);
    num(a,'frameCap','프레임 제한 · 0=전체',0,300,1);
    a.append(el('p','여러 명이면 한 번에 한 사람만 고칩니다. 얼굴 번호·추가 시트를 바꾼 뒤 결과를 다시 넣으세요.','hint'));
  }
  if(k==='writer'){
    d.engine=['gemma4_image','qwen_image'].includes(d.engine)?d.engine:'h3_video';
    select(p,'engine','작성 엔진',[
      ['h3_video','H3 영상 Writer'],
      ['gemma4_image','Gemma4 · 정지 이미지'],
      ['qwen_image','QwenVL · 정지 이미지'],
    ],true);
    if(d.engine==='gemma4_image'||d.engine==='qwen_image'){
      d.target='image_h3';
      d.writerBackend=d.engine==='qwen_image'?'qwen':'gemma4';
      select(p,'target','적용 대상',[['image_h3','H3 이미지'],['image','Krea 이미지']]);
      writerRefControls(p,d,'writer');
      writerBackendControls(p,d,{showBackend:false,hint:d.engine==='qwen_image'
        ?'QwenVL 로컬 작성. 위 참조·프리셋을 그대로 씁니다.'
        :'Gemma4 작성. 이미지/H3 탭 생성은 그 탭 첨부·설정을 씁니다.'});
    }else{
      select(p,'wmode','입력 방식',[['T2VA','텍스트'],['I2VA','첫 이미지'],['Reference','레퍼런스']],true);
      if(d.wmode!=='T2VA')media(p,'image','프롬프트용 이미지','image');
    }
  }
  if(k!=='image'&&k!=='image_h3'&&k!=='edit'&&k!=='tools')field(p,'prompt',k==='extend'?'이어질 행동':'장면과 행동','area',
    {required:true,placeholder:'누가 무엇을 하는지 적으세요.'});
  if(k!=='image'&&k!=='image_h3'&&k!=='edit'&&k!=='tools'&&!(k==='writer'&&(d.engine==='gemma4_image'||d.engine==='qwen_image')))filmingChoices(p,d);
  if(k==='video'||k==='extend'){
    const label=el('label',undefined,'writer-option'),check=el('input');check.type='checkbox';check.name='queueWriter';
    check.checked=!!d.queueWriter;label.append(check,el('span','현재 Writer 설정으로 프롬프트 작성 후 생성'));p.append(label);
    check.onchange=()=>{setDraft('queueWriter',check.checked,k);draw();p.querySelector('[name=queueWriter]')?.focus({preventScroll:true})};
    if(check.checked){
      const w=drafts.writer||defaults('writer');
      const source=w.wmode==='T2VA'?'텍스트':w.image?'Writer 이미지 · '+(w.imageSelectedFile?.label||w.image.split('/').pop()):
        w.wmode==='I2VA'?'이 영상의 시작 이미지':'Writer에서 참조 이미지 선택 필요';
      const hint=el('p','예약 순서가 되면 Writer가 작성합니다. '+source+' · Thinking '+(w.thinking==='on'?'켬':'끔'),'hint');
      hint.id='writer-queue-help';check.setAttribute('aria-describedby',hint.id);p.append(hint);
    }
  }
  if(k==='image'){
    canvasControls(p,d,{sheetHint:true});
    imageControls(p);
    const output=el('details');output.append(el('summary','네거티브 프롬프트 · Rebalance · 업스케일'));p.append(output);
    field(output,'negative','네거티브 프롬프트 · #5','area');
    select(output,'rebalance','Krea 2 Rebalance · #28',[['0','끔'],['1','켬']]);
    select(output,'upscale','SeedVR2 업스케일 · #26',[['Force Index 0','끔'],['Force Index 1','켬'],['Auto','VRAM에 따라 자동']]);
    const g=configs.image.graph;
    select(output,'qualityTier','업스케일 품질 · #45',[['Auto','VRAM에 따라 자동'],['Force Index 0','저용량 · '+g[46].inputs.value+'px'],['Force Index 1','고화질 · '+g[47].inputs.value+'px']]);
  }else if(k==='image_h3'){
    /* Controls are rendered in imageH3Controls(). */
  }else if(k==='edit'){
    /* Controls are rendered in editControls(). */
  }else if(k==='video'){
    if(d.branch==='ref')select(p,'pov','남성 1인칭 POV',[['off','끔'],['on','켬']],true);
    const r=pair(p);speed(r);num(r,'seconds','영상 길이 · 초',5,15,.5);
    const a=adv(p);select(a,'ratio','화면 비율',['자동 · 텍스트 16:9 / 참조 이미지 비율','16:9 가로','9:16 세로','1:1 정사각','4:3 가로','3:4 세로','3:2 사진 가로','2:3 사진 세로']);num(a,'scale','해상도 배율',.25,1.5,.05);
    if(d.branch==='ref'&&d.pov!=='on'){
      if(!d.useSheet)media(a,'person','인물 참조 · 선택(시트 미사용 시)','image');
      media(a,'background','배경 참조 · 선택','image');
    }
    seedControls(a);
  }else if(k==='extend'){
    const r=pair(p);speed(r);select(r,'length','새 구간 길이',[['124','약 5초'],['243','약 10초'],['362','약 15초']]);
    const a=adv(p);select(a,'restore','SeedVR2 시작 프레임',[['1','영상 끝 5프레임 복원'],['0','복원 후 캐릭터 시트 합성'],['2','직접 올린 PNG 복원']],true);
    if(d.restore==='0'&&!d.withoutSheet){num(a,'brow','눈썹 결',0,1.5,.05);num(a,'skin','피부톤',0,1,.05)}
    seedControls(a);
  }else if(k==='tools'){
    /* Controls are rendered above. */
  }else if(k==='writer'){
    d.autoVram??='on';
    if(d.engine==='h3_video'){
      if(!d.model&&modelList.length)d.model=(modelList.find(m=>/gemma4/i.test(m.id))||modelList[0]).id;
      select(p,'target','작성 기준 워크플로우',[['video','영상 생성'],['extend','영상 이어가기']],true);
      const context=el('p','워크플로우 설정 확인 중…','hint');context.setAttribute('role','status');p.append(context);
      writerFormat(d.target).then(format=>{context.textContent=format.label}).catch(e=>{context.textContent=e.message});
      const a=adv(p);select(a,'model','PC 로컬 모델',modelList.map(m=>[m.id,m.id.split(/[\\/]/).pop()]));select(a,'thinking','Thinking',[['off','끔'],['on','켬']]);select(a,'autoVram','Auto VRAM',[['on','켬'],['off','끔']]);
    }else{
      const a=adv(p);select(a,'autoVram','작성 직전 VRAM 비우기',[['on','켬'],['off','끔']]);
    }
  }
  if(k!=='writer'&&k!=='edit'&&k!=='tools')showLoras(p,k);
  $('#run').disabled=locked.has(k)||Array.from(filesPending).some(x=>x.startsWith(k+':'));
  $('#run').textContent=locked.has(k)?'처리 중…':modes[k][3];
  showResult();
}
function graphFor(k,d){
  const source=k==='tools'?(configs.tools||configs.face_fix):configs[k];
  const g=JSON.parse(JSON.stringify(source.graph)), n=i=>g[i].inputs;
  if(d.seedPolicy==='random')d.seed=crypto.getRandomValues(new Uint32Array(1))[0];
  if(k==='tools'){
    n(260).video=need(d.video,'고칠 영상');
    n(260).frame_load_cap=Math.max(0,Number(d.frameCap)||0);
    const face=need(d.sheet,'얼굴 / 캐릭터 시트');
    n(257).image=face;
    // Identity lock on the tracker + PixelAI H3 ref_image_0 (existing 257→258→259 chain).
    n(163).identity_reference=['257',0];
    n(163).select=d.faceSelect||'largest_face';
    n(163).select_index=Math.max(0,Number(d.faceIndex)||0);
    n(163).identity_track=d.identityTrack!=='off';
    if(d.faceSelect==='smallest_face'||Number(d.faceIndex)>0)n(163).identity_track=false;
    for(const key of Object.keys(n(164)))if(/^ref_images\.ref_image_\d+$/.test(key)&&key!=='ref_images.ref_image_0')delete n(164)[key];
    filledToolsExtraRefs(d).forEach((ref)=>{
      const loadId=String(500+ref.refIndex);
      const resizeA=String(520+ref.refIndex);
      const resizeB=String(540+ref.refIndex);
      g[loadId]={class_type:'LoadImage',inputs:{image:ref.file},_meta:{title:'Face ref '+ref.picture}};
      g[resizeA]={class_type:'ResizeImageMaskNode',inputs:{
        input:[loadId,0],resize_type:'scale total pixels','resize_type.megapixels':2,scale_method:'area',
      },_meta:{title:'Face resize A '+ref.picture}};
      g[resizeB]={class_type:'ResizeImageMaskNode',inputs:{
        input:[resizeA,0],resize_type:'scale to multiple','resize_type.multiple':32,scale_method:'area',
      },_meta:{title:'Face resize B '+ref.picture}};
      n(164)['ref_images.ref_image_'+ref.refIndex]=[resizeB,0];
    });
    return g;
  }
  if(k==='edit'){
    const eng=editEngine();
    const source=configs[editConfigKey()]||configs.edit;
    const eg=JSON.parse(JSON.stringify(source.graph)), en=i=>eg[i].inputs;
    if(eng==='qwen'){
      Object.assign(en(1),{unet_name:d.unet,weight_dtype:d.weightDtype||'default'});
      en(2).clip_name=d.clipName;en(3).vae_name=d.vaeName;
      en(4).image=need(d.image,'편집할 이미지');
      Object.assign(en(5),{prompt:need((d.prompt||'').trim(),'편집 지시'),negative_prompt:'',resolution:Number(d.resolution||0)});
      for(const key of Object.keys(en(5)))if(key.startsWith('images.'))delete en(5)[key];
      en(5)['images.image_1']=['4',0];en(5).vae=['3',0];
      filledEditExtraRefs(d).forEach((ref,idx)=>{
        const n=idx+2,loadId=String(100+n);
        eg[loadId]={class_type:'LoadImage',inputs:{image:ref.file},_meta:{title:'참조 image_'+n}};
        en(5)['images.image_'+n]=[loadId,0];
      });
      Object.assign(en(6),{seed:+d.seed,steps:+d.steps,cfg:+d.cfg,sampler_name:d.sampler,scheduler:d.scheduler,denoise:+d.denoise});
      return eg;
    }
    if(eng==='h3'){
      Object.assign(en(1),{unet_name:d.unet,weight_dtype:d.weightDtype||'default'});
      en(2).clip_name=d.clipName;en(2).device='cpu';en(3).vae_name=d.vaeName;
      en(4).image=need(d.image,'편집할 이미지');
      Object.assign(en(5),{prompt:need((d.prompt||'').trim(),'편집 지시'),width:0,height:0});
      for(const key of Object.keys(en(5)))if(key.startsWith('images.'))delete en(5)[key];
      en(5)['images.image_1']=['4',0];
      if(d.useVaeRef===false)delete en(5).vae;else en(5).vae=['3',0];
      filledEditExtraRefs(d).forEach((ref,idx)=>{
        const picture=idx+2,loadId=String(100+picture);
        eg[loadId]={class_type:'LoadImage',inputs:{image:ref.file},_meta:{title:'Picture '+picture}};
        en(5)['images.image_'+picture]=[loadId,0];
      });
      Object.assign(en(7),{seed:+d.seed,steps:+d.steps,cfg:+d.cfg,sampler_name:d.sampler,scheduler:d.scheduler,denoise:+d.denoise});
      return eg;
    }
    const lora=editLoraName(d);
    if(!editLoraAvailable(lora))
      throw Error('편집 LoRA가 없습니다. models/loras/에 '+lora+' 를 넣으세요.'+(editTask(d)==='general'?' (General Edit 2.0: krea2_general_edit_v2.safetensors 또는 _r128)':''));
    Object.assign(n(1),{unet_name:d.unet,weight_dtype:d.weightDtype||'default'});
    n(2).clip_name=d.clipName;n(3).vae_name=d.vaeName;
    Object.assign(n(4),{lora_name:lora,strength_model:Number(d.loraStrength)});
    n(5).image=need(d.image,'편집할 이미지');
    Object.assign(n(7),{ref_boost:Number(d.ref_boost),ref_boost_a:Number(d.ref_boost_a),fit_mode:d.fit_mode,
      ref_position:d.ref_position,ref_position_a:d.ref_position_a});
    Object.assign(n(9),{aspect_ratio:migrateEditRatio(d.canvasRatio,editRatios),megapixels:Number(d.megapixels)});
    Object.assign(n(10),{prompt:need((d.prompt||'').trim(),'편집 지시'),grounding_px:Number(d.grounding_px)});
    Object.assign(n(11),{prompt:'',grounding_px:Number(d.grounding_px)});
    Object.assign(n(12),{seed:+d.seed,steps:+d.steps,cfg:+d.cfg,sampler_name:d.sampler,scheduler:d.scheduler,denoise:+d.denoise});
    const person=d.person||d.image2||filledEditExtraRefs(d)[0]?.file;
    if(person){
      g['15']={class_type:'LoadImage',inputs:{image:person},_meta:{title:'인물 참조'}};
      g['16']={class_type:'VAEEncode',inputs:{pixels:['15',0],vae:['3',0]},_meta:{title:'인물 Latent'}};
      n(7).source_latent_b=['16',0];n(7).source_image_b=['15',0];
      n(10).image_b=['15',0];n(11).image_b=['15',0];
      if(!d.ref_position||d.ref_position.startsWith('aligned'))n(7).ref_position='beside (right of target)';
      if(!d.ref_position_a||d.ref_position_a.startsWith('beside'))n(7).ref_position_a='aligned (trained)';
    }
    return g;
  }
  if(k==='image_h3'){
    Object.assign(n(1),{unet_name:d.unet,weight_dtype:d.weightDtype||'default'});
    // 32B MiniMax TE is ~15GB; GPU staging via aimdo kills 16GB hosts. Encode on CPU, sample on GPU.
    n(2).clip_name=d.clipName;n(2).device='cpu';n(3).vae_name=d.vaeName;
    const textOnly=d.branch==='text';
    const [width,height]=canvasSize(d.canvasRatio||'9:16 (Portrait)',d.megapixels??1.5,32);
    let h3Prompt=need((d.prompt||'').trim(),'장면 설명');
    // Writer prewrite already embeds the photo-preset note; raw submits append it here.
    if(!d.english){
      const note=h3PhotoPresetPromptNote(d);
      if(note)h3Prompt=h3Prompt+'\n\n'+note;
    }
    Object.assign(n(5),{prompt:h3Prompt,width,height});
    for(const key of Object.keys(n(5)))if(key.startsWith('images.'))delete n(5)[key];
    if(textOnly){
      // Text-to-image: no Picture refs. Keep explicit canvas size (0,0 would fall back to 2048²).
      delete n(5).vae;
      delete g['4'];
    }else{
      n(4).image=need(d.sheet,'캐릭터 시트');
      n(5)['images.image_1']=['4',0];
      if(d.useVaeRef===false)delete n(5).vae;else n(5).vae=['3',0];
      filledH3ExtraRefs(d).forEach((ref,idx)=>{
        const picture=idx+2,loadId=String(100+picture);
        g[loadId]={class_type:'LoadImage',inputs:{image:ref.file},_meta:{title:'Picture '+picture}};
        n(5)['images.image_'+picture]=[loadId,0];
      });
    }
    Object.assign(n(7),{seed:+d.seed,steps:+d.steps,cfg:+d.cfg,sampler_name:d.sampler,scheduler:d.scheduler,denoise:+d.denoise});
    for(const id of loraSlots(k)){
      if(d['lora'+id])n(id).lora_name=d['lora'+id];
      if(d['strength'+id]!==undefined)n(id).strength_model=+d['strength'+id];
    }
    return g;
  }
  if(k==='image'){
    n(19).index=+d.branch;n(21).aspect_ratio=d.canvasRatio;n(21).megapixels=Number(d.megapixels);n(64).preset=d.preset;
    Object.assign(n(1),{unet_name:d.unet,weight_dtype:d.weightDtype});
    n(2).clip_name=savedClip()||d.clipName;n(3).vae_name=d.vaeName;
    Object.assign(n(7),{seed:+d.seed,steps:+d.steps,cfg:+d.cfg,sampler_name:d.sampler,scheduler:d.scheduler,denoise:+d.denoise});
    if(g[7].class_type==='KreaSheetKSampler')n(7).sheet_quality=d.imageSheetQuality||'20스텝';
    if('sheet_method' in n(64))n(64).sheet_method=d.imageSheetMethod||'한 장으로 생성';
    n(64).scene_request=(d.preset!==presets[0]&&d.preset!==presets[presets.length-1])?(d.prompt||'').trim():'';
    n(67).value=d.prompt;n(68).value=d.fixedConditions;n(29).value=Number(d.instructionMode);
    if(g[10]?.class_type==='AILab_QwenVL_PromptEnhancer')
      n(10).enhancement_style=d.writingStyle==='faithful'?'📝 Enhance':'📝 Detailed Visual';
    for(const id of [32,33,34,35])n(id).value=d['rule'+id];
    n(5).text=d.negative;n(28).index=Number(d.rebalance);n(26).mode=d.upscale;n(45).mode=d.qualityTier;
    if(d.branch==='1'){
      const files=filledKreaRefs(d);
      if(!files.length)throw Error('참조 사진을 한 장 이상 넣으세요.');
      n(12).image=files[0];
      g[12]._meta={title:'참조 사진 1'};
      let last=['12',0];
      for(let i=1;i<files.length;i++){
        const loadId=String(200+i),batchId=String(220+i);
        g[loadId]={class_type:'LoadImage',inputs:{image:files[i]},_meta:{title:'참조 사진 '+(i+1)}};
        g[batchId]={class_type:'ImageBatch',inputs:{image1:last,image2:[loadId,0]},_meta:{title:'참조 묶음 '+(i+1)}};
        last=[batchId,0];
      }
      if(files.length>1){
        n(13).image=last;
        const note='\nReference photos are numbered 1–'+files.length+' in upload order (empty slots skipped). When the user says photo N, 사진 N, or N번, use that numbered reference.';
        for(const id of [34,35])n(id).value=(d['rule'+id]||n(id).value||'')+note;
      }
    }
  }else if(k==='video'){
    const ref=d.branch==='ref',pov=ref&&d.pov==='on';
    const frameUse=d.frameUse||'first';
    const useFirst=ref&&frameUse!=='last';
    const useLast=ref&&(frameUse==='last'||frameUse==='both');
    const firstFile=useFirst?need(d.image,'첫 프레임'):(useLast?need(d.last,'마지막 프레임'):emptyImage);
    const lastFile=useLast?need(d.last,'마지막 프레임'):emptyImage;
    n(1).value=d.prompt;n(2).value=+d.speed;n(3).noise_seed=+d.seed;
    Object.assign(n(4),{mode:ref?'Reference → 영상':'텍스트 → 영상',image:ref?firstFile:emptyImage,
      first_frame:useFirst,last_frame:useLast&&!pov,pov,seconds:+d.seconds,aspect_ratio:d.ratio,scale:+d.scale,...filmingInputs(d)});
    const stamp=new Intl.DateTimeFormat('en-CA',{timeZone:'Asia/Seoul',year:'numeric',month:'2-digit',day:'2-digit'}).format(new Date());
    n(29).filename_prefix=n(29).filename_prefix.replace(/\/\d{4}-\d{2}-\d{2}\//,'/'+stamp+'/');
    n(4).last_frame_image=(useLast&&!pov)?lastFile:emptyImage;
    const sheetOn=ref&&!pov&&!!d.useSheet;
    const personFile=sheetOn?need(d.sheet,'캐릭터 시트'):(d.person||'');
    const personOn=ref&&!pov&&!!personFile;
    n(4).person=personOn;n(4).person_image=personOn?personFile:emptyImage;
    const bgOn=ref&&!pov&&!!d.background;
    n(4).background=bgOn;n(4).background_image=bgOn?d.background:emptyImage;
  }else{
    n(1).file=need(d.video,'원본 영상');n(2).value=d.prompt;n(22).value=+d.speed;n(32).noise_seed=+d.seed;n(20).length=+d.length;n(48).value=+d.restore;
    Object.assign(n(41),{without_sheet:!!d.withoutSheet,sheet:d.withoutSheet?autoSheet:(d.sheet||autoSheet)});
    if(g[74])n(41).quality=d.sheetQuality||'20스텝';
    if(g[101])n(101).method=d.sheetMethod||'한 장으로 생성';
    if(g[141]){
      n(57).value=subjects.find(([id])=>id===subjectCode(d.person))[1];
      n(141).sheet=d.sheetB||autoSheet;
    }else{
      if(g[57])n(57).value=+d.person||0;
      n(41).person=n(43)['영상 인물 번호']=+d.person||0;
    }
    n(20).background=d.background||noBackground;
    Object.assign(n(20),filmingInputs(d));
    if(d.restore==='2')n(44).image=need(d.manual,'첫 프레임');
    Object.assign(n(43),{'눈썹 결':+d.brow,'피부톤':+d.skin});
  }
  for(const id of loraSlots(k,k==='video'&&d.branch==='ref'&&d.pov==='on')){
    if(d['lora'+id])n(id).lora_name=d['lora'+id];if(d['strength'+id]!==undefined)n(id).strength_model=+d['strength'+id];
  }
  return g;
}
async function writerFormat(target,snapshot){
  if(!configs[target])configs[target]=await api('/mobile/config/'+target);
  const settings=snapshot||{...defaults(target),...drafts[target]};
  let ratio,seconds,description;
  if(target==='extend'){
    ratio='auto';seconds=Number(settings.length)/Number(configs.extend.graph[36].inputs.fps);
    description='원본 영상 비율 · 새 구간';
  }else{
    const fixed=String(settings.ratio).match(/^(\d+:\d+)/);
    ratio=fixed?.[1]||(settings.branch==='text'?'16:9':'auto');
    description=ratio==='auto'?'자동 · 참조 이미지 비율':ratio;
    seconds=Number(settings.seconds);
  }
  if(!Number.isFinite(seconds)||seconds<=0||seconds>20)throw Error('대상 워크플로우에서 영상 길이를 확인하세요.');
  return {ratio,seconds,label:description+' · '+Number(seconds.toFixed(2))+'초 기준'};
}
async function attachQueuedWriter(graph,k,d){
  const w={...defaults('writer'),...drafts.writer};
  if(!w.model){
    const available=(modelList.length?modelList:(await api('/h3studio/models')).models.filter(m=>m.runtime_ready&&m.family==='gguf'));
    w.model=(available.find(m=>/gemma4/i.test(m.id))||available[0])?.id;
  }
  if(!w.model)throw Error('사용 가능한 Writer 모델이 없습니다.');
  const id=String(Math.max(...Object.keys(graph).map(Number))+1);
  const format=await writerFormat(k,d),promptNode=k==='video'?'1':'2';
  const inputs={brief:[promptNode,0],model_id:w.model,mode:w.wmode,thinking:w.thinking==='on',
    auto_vram:w.autoVram!=='off',aspect_ratio:format.ratio,duration_seconds:format.seconds,...filmingInputs(d)};
  if(w.wmode!=='T2VA'){
    let image=w.image;
    if(!image&&w.wmode==='I2VA'){
      if(k==='extend')image=d.restore==='2'?d.manual:(await post('/mobile/continuation-frame',{video:d.video})).name;
      else if(d.branch==='ref')image=d.image;
    }
    if(!image)throw Error('Writer 탭에서 프롬프트에 사용할 이미지를 선택하세요.');
    const imageId=String(Number(id)+1);
    graph[imageId]={class_type:'LoadImage',inputs:{image}};inputs.image=[imageId,0];
  }
  if(k==='extend'){
    // Gate restoration and sheet generation on the same Writer job as the new segment.
    for(const node of Object.values(graph))for(const [name,link] of Object.entries(node.inputs)){
      if(Array.isArray(link)&&link[0]==='1'&&link[1]===0)node.inputs[name]=[id,1];
    }
    inputs.source_video=['1',0];
  }
  graph[id]={class_type:'H3QueuedPromptWriter',inputs,_meta:{title:'H3 Writer · 예약 프롬프트 작성'}};
  graph[k==='video'?'4':'20'].inputs.prompt=[id,0];
}
function attachQueuedImageWriter(graph,d){
  // Use only H3 image-tab attachments/settings — no Writer-tab round trip.
  const brief=need((d.prompt||'').trim(),'장면 설명');
  const notes=imageH3PictureNotes(d);
  const guided=notes.length?brief+'\n첨부 참조:\n'+notes.join('\n'):brief;
  const id=String(Math.max(...Object.keys(graph).map(Number))+1);
  const briefId=String(Number(id)+1);
  const preset=normalizeImageWriterPreset(d);
  graph[briefId]={class_type:'PrimitiveStringMultiline',inputs:{value:guided},_meta:{title:'장면 설명'}};
  graph[id]={class_type:'H3QueuedImagePromptWriter',inputs:{
    brief:[briefId,0],
    writing_style:d.writingStyle==='enriched'?'enriched':'faithful',
    preset,
    sheet:!!d.sheet,
    auto_vram:d.autoVram!=='off',
  },_meta:{title:'Gemma4 · 예약 이미지 프롬프트'}};
  graph['5'].inputs.prompt=[id,0];
}
async function writerResult(session){
  let missing=0;
  for(;;){
    try{
      const result=await api('/h3studio/mobile-jobs/'+encodeURIComponent(session),{cache:'no-store',signal:AbortSignal.timeout(12000)});
      if(typeof result?.prompt==='string')return result.prompt;
      if(!result?.pending)throw Error('결과 응답을 받지 못했습니다.');
      missing=0;
      if(mode==='writer')message('PC에서 프롬프트를 작성하고 있습니다…');
    }catch(error){
      if(error.code&&!(error.code==='MOBILE_JOB_MISSING'&&++missing<3))throw error;
      if(error.status===404&&!error.code)throw Error('PC에서 작성 요청을 찾을 수 없습니다. 다시 작성해 주세요.');
      if(mode==='writer')message('PC에 다시 연결해 작성 결과를 확인하고 있습니다…');
    }
    await new Promise(resolve=>setTimeout(resolve,1800));
  }
}
async function writeGemmaImageFromWriter(d,{owner='writer',freeVram=true}={}){
  const preset=normalizeImageWriterPreset(d);
  const textOnly=owner==='image_h3'&&d.branch==='text';
  const body={prompt:guidedWriterBrief(d,owner),writing_style:d.writingStyle==='enriched'?'enriched':'faithful',
    preset:textOnly&&preset==='scene'?'none':preset,
    sheet:!textOnly&&!!d.sheet};
  let status=null;
  try{status=await api('/h3studio/status',{cache:'no-store',signal:AbortSignal.timeout(12000)})}
  catch(err){if(err.offline||err.code==='COMFYUI_BUSY')throw err;throw Object.assign(Error('PC 상태를 확인할 수 없습니다.'),{cause:err,offline:true})}
  if(freeVram&&d.autoVram!=='off'&&!comfyQueueBusy(status))await prepareEngineVram({label:'프롬프트 작성용 메모리'});
  const result=await api('/mobile/h3-image-prompt',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(body),signal:AbortSignal.timeout(390000)});
  const prompt=(result?.positive_prompt||'').trim();
  if(!prompt)throw Error('Gemma4가 이미지 프롬프트를 반환하지 않았습니다.');
  return prompt;
}
function qwenWriterSystem(d,{edit=false}={}){
  const presetNote=IMAGE_WRITER_PRESET_NOTES[normalizeImageWriterPreset(d)]||'';
  const base=edit?editEnrichSystem(d):(d.writingStyle==='faithful'
    ?'You translate the user\'s scene description into one clear English image prompt. Preserve every meaningful detail. Do not invent new people, props, wardrobe, or lighting. Output only the English prompt.'
    :'You rewrite the user\'s scene description into one clear English image prompt. Translate Korean if needed. Preserve every concrete detail, then concretize only vague wording. Do not invent a new person or unrelated props. Output only the English prompt.');
  return presetNote?base+'\n'+presetNote:base;
}
async function writeQwenImageInstruction(d,{owner='image',edit=false}={}){
  const brief=guidedWriterBrief(d,owner);
  const model=editEnrichModel();
  const faithful=d.writingStyle==='faithful';
  const styles=(await api('/object_info/AILab_QwenVL_PromptEnhancer')).AILab_QwenVL_PromptEnhancer.input.required.enhancement_style;
  const styleChoices=Array.isArray(styles[0])?styles[0]:styles[1]?.options||[];
  const enhancement_style=faithful
    ?(styleChoices.includes('📝 Enhance')?'📝 Enhance':styleChoices[0])
    :(styleChoices.includes('📝 Detailed Visual')?'📝 Detailed Visual':(styleChoices.includes('📝 Enhance')?'📝 Enhance':styleChoices[0]));
  const graph={
    '1':{class_type:'AILab_QwenVL_PromptEnhancer',inputs:{
      model_name:model,quantization:'None (FP16)',attention_mode:'auto',use_torch_compile:false,device:'auto',
      prompt_text:brief,enhancement_style,custom_system_prompt:qwenWriterSystem(d,{edit}),
      max_tokens:edit?256:384,temperature:faithful?0.2:0.4,top_p:0.9,repetition_penalty:1.1,keep_model_loaded:false,seed:1}},
    '2':{class_type:'PreviewAny',inputs:{source:['1',0]},_meta:{title:edit?'영문 편집 지시':'영문 이미지 프롬프트'}}
  };
  const queued=await api('/prompt',{method:'POST',headers:{'Content-Type':'application/json'},signal:AbortSignal.timeout(60000),
    body:JSON.stringify({prompt:graph,client_id:uuid(),extra_data:{phone_studio_brief:(brief).slice(0,100)},partial_execution_targets:['2']})});
  return await awaitJobNodeText(queued.prompt_id,['2','1']);
}
function injectPrewrittenImagePrompt(graph,d,english){
  const id='80';
  graph[id]={class_type:'PrimitiveStringMultiline',inputs:{value:english},_meta:{title:'Writer 영문 프롬프트'}};
  const branch=Number(d.branch)||0;
  graph['19'].inputs['value'+branch]=[id,0];
}
async function writePrompt(d,{aspectRatio,durationSeconds,imageFile,brief}={}){
  if(d.pendingWriter)return writerResult(d.pendingWriter);
  if(!d.model){
    const available=(modelList.length?modelList:(await api('/h3studio/models')).models.filter(m=>m.runtime_ready&&m.family==='gguf'));
    d.model=(available.find(m=>/gemma4/i.test(m.id))||available[0])?.id;
  }
  if(!d.model)throw Error('사용 가능한 Writer 모델이 없습니다.');
  const state=await api('/h3studio/status',{cache:'no-store'});
  if(state.active_request_id)throw Error('PC의 Writer가 다른 프롬프트를 작성 중입니다. 완료 후 다시 눌러 주세요.');
  const format=aspectRatio?{ratio:String(aspectRatio).split(' ')[0],seconds:durationSeconds??5}:await writerFormat(d.target);
  if(d.autoVram!=='off'){
    try{
      const {releaseComfyVramWhenIdle}=await import('/extensions/ComfyUI-MiniMaxH3-Prompt-Writer/vram_handoff.js');
      await releaseComfyVramWhenIdle({getStatus:()=>api('/h3studio/status'),freeComfyVram:async()=>{
        const r=await fetch('/free',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({unload_models:true,free_memory:true})});if(!r.ok)throw Error('PC의 모델 메모리를 해제할 수 없습니다.')
      }});
    }catch(err){
      if(err.code==='COMFYUI_BUSY'||err.code==='COMFYUI_BECAME_BUSY')throw err;
      await prepareEngineVram({label:'Writer용 메모리'});
    }
  }
  const session=uuid();
  const creative=brief??d.prompt;
  if(d.wmode!=='T2VA'){
    const file=imageFile||d.image;
    if(!file)throw Error('Writer에 사용할 이미지를 선택하세요.');
    const r=await fetch(view(file));if(!r.ok)throw Error('참조 이미지를 열 수 없습니다.');
    const form=new FormData();form.append('session_id',session);form.append('mode',d.wmode);form.append('file',await r.blob(),file.split('/').pop());await api('/h3studio/media/upload',{method:'POST',body:form});
  }
  setDraft('pendingWriter',session,'writer');
  try{
    const value=await api('/h3studio/generate',{method:'POST',headers:{'Content-Type':'application/json'},signal:AbortSignal.timeout(12000),
      body:JSON.stringify({mobile_background:true,session_id:session,mode:d.wmode,creative_brief:creative,model_id:d.model,
        format_source:'workflow',aspect_ratio:format.ratio,duration_seconds:format.seconds,thinking:d.thinking==='on',unload_after:true,...filmingInputs(d)})});
    if(typeof value?.prompt==='string')return value.prompt;
  }catch(error){if(error.code||error.status&&error.status<500)throw error}
  return writerResult(session);
}
const EDIT_ENRICH_SYSTEM_FAITHFUL='You translate the user\'s image-edit instruction into clear English. Preserve every meaningful word and detail: colors, clothing, materials, counts, left/right, body ownership, contact, quoted text, and negations. Do not add new details, props, lighting, or style. Do not invent a new person or scene. Keep the instruction concise. Output only the English edit instruction with no quotes, labels, or commentary.';
const EDIT_ENRICH_SYSTEM_ENRICHED='You rewrite the user\'s image-edit instruction into one clear English edit prompt. Translate Korean or any other language into English. Preserve every concrete detail: colors, clothing, materials, counts, left/right, body ownership, contact, quoted text, and negations. Concretize only vague how/where wording; do not invent a new person, scene, or unrelated props. Output only the English edit instruction with no quotes, labels, or commentary.';
function editEnrichModel(){
  return configs.image?.graph?.[10]?.inputs?.model_name
    ||configs.edit?.graph?.[10]?.inputs?.model_name
    ||'Qwen3-VL-8B-Instruct-Unredacted-MAX-FP8';
}
function editEnrichSystem(d){
  const base=d?.writingStyle==='faithful'?EDIT_ENRICH_SYSTEM_FAITHFUL:EDIT_ENRICH_SYSTEM_ENRICHED;
  const presetNote=IMAGE_WRITER_PRESET_NOTES[normalizeImageWriterPreset(d)]||'';
  return presetNote?base+'\n'+presetNote:base;
}
async function awaitJobNodeText(promptId,nodeIds,timeoutMs=240000){
  const started=Date.now();
  while(Date.now()-started<timeoutMs){
    await new Promise(resolve=>setTimeout(resolve,700));
    let response;
    try{response=await fetch('/api/jobs/'+encodeURIComponent(promptId),{cache:'no-store',signal:AbortSignal.timeout(12000)})}
    catch{continue}
    if(response.status===404||!response.ok)continue;
    const job=await response.json();
    if(job.status==='pending'||job.status==='in_progress')continue;
    if(job.status==='failed')throw Error(job.execution_error?.exception_message||'영문 정리에 실패했습니다.');
    if(job.status==='cancelled')throw Error('영문 정리가 취소됐습니다.');
    if(job.status==='completed'){
      for(const id of nodeIds){
        const out=job.outputs?.[id];
        if(!out)continue;
        if(Array.isArray(out.text)&&out.text[0])return String(out.text[0]).trim();
        if(Array.isArray(out.string)&&out.string[0])return String(out.string[0]).trim();
      }
      throw Error('영문 정리 결과를 읽지 못했습니다.');
    }
  }
  throw Error('영문 정리가 시간 초과됐습니다.');
}
async function enrichEditInstruction(d){
  if(normalizeWriterBackend(d)==='gemma4')return await writeGemmaImageFromWriter(d,{owner:'edit',freeVram:false});
  return await writeQwenImageInstruction(d,{owner:'edit',edit:true});
}
function editPromptField(p,d){
  field(p,'prompt','편집 지시 · 한국어 가능','area',{required:true,placeholder:'예: 빨간 우비로 바꿔 줘. 얼굴·포즈는 그대로.'});
  writerBackendControls(p,d,{hint:normalizeWriterBackend(d)==='gemma4'
    ?'Gemma4가 편집 지시·참조·프리셋을 영문으로 정리합니다.'
    :'QwenVL이 한→영 번역·구체화합니다(담백/풍성).'});
  const preview=button('영문 지시만 미리보기',()=>submitStudio(true));
  preview.disabled=locked.has('edit')||Array.from(filesPending).some(key=>key.startsWith('edit:'));
  p.append(preview);
  if(d.english)p.append(el('p','최근 영문 정리 · '+d.english,'written'));
}
$('#form').onsubmit=e=>{e.preventDefault();return submitStudio()};
function studioSubmitError(err){
  if(err.name==='TimeoutError'||err.name==='AbortError')return 'PC 응답이 지연되고 있습니다. 연결을 확인한 뒤 다시 눌러 주세요.';
  if(err.code==='COMFYUI_BUSY'||err.code==='COMFYUI_BECAME_BUSY')return err.message||'PC가 생성 중입니다. 대기열이 끝난 뒤 다시 시도하세요.';
  if(err.code==='GENERATION_BUSY')return 'PC의 Writer가 이미 작업 중입니다. 완료 후 다시 눌러 주세요.';
  if(err.offline||err instanceof TypeError)return err.message||'PC에 연결할 수 없습니다. ComfyUI와 Tailscale 연결을 확인한 뒤 다시 눌러 주세요.';
  return err.message||String(err);
}
async function runStudioQueuedJob(item){
  const {k,preview}=item;
  const d=item.d;
  const job=jobs.find(j=>j.id===item.id);
  const label=({image:'Krea 2',image_h3:'H3',edit:EDIT_ENGINES[d.editEngine||editEngine()]?.vram||'편집'})[k]||modes[k][1];
  prepActive=item;
  try{
    if(item.cancel)throw Object.assign(Error('준비를 취소했습니다.'),{cancelled:true});
    setPrepStatus(job,'vram',label+' · 준비·작성을 대기열에서 처리합니다…');
    await prepareQueuedStudioJob(k,d,{label});
    if(item.cancel)throw Object.assign(Error('준비를 취소했습니다.'),{cancelled:true});
    if(k==='image'){
      if(normalizeWriterBackend(d)==='gemma4'){
        setPrepStatus(job,'writer','Gemma4로 영문 프롬프트를 작성하는 중…');
        const english=await writeGemmaImageFromWriter(d,{owner:'image',freeVram:false});
        d.english=english;
        if(preview){
          setDraft('english',english,'image');
          if(job){job.status='완료';job.prep=null;job.english=english;job.preview=true;save()}
          if(mode===k){message('영문 프롬프트를 정리했습니다.');showResult()}
          return;
        }
      }
    }else if(k==='image_h3'){
      if(d.queueWriter){
        syncH3PhotoPreset(d);
        setPrepStatus(job,'writer',normalizeWriterBackend(d)==='qwen'?'QwenVL로 영문 프롬프트를 작성하는 중…':'Gemma4로 영문 프롬프트를 작성하는 중…');
        const english=normalizeWriterBackend(d)==='qwen'
          ?await writeQwenImageInstruction(d,{owner:'image_h3'})
          :await writeGemmaImageFromWriter(d,{owner:'image_h3',freeVram:false});
        d.english=english;d.prompt=english;
      }else syncH3PhotoPreset(d);
    }else if(k==='edit'){
      const eng=d.editEngine||editEngine();
      if(eng==='krea2'&&!loras.length){
        const inputs=(await api('/object_info/LoraLoaderModelOnly')).LoraLoaderModelOnly.input.required;
        loras=Array.isArray(inputs.lora_name[0])?inputs.lora_name[0]:inputs.lora_name[1].options;
      }
      if(eng==='krea2'){
        if(!editRatios){
          const spec=(await api('/object_info/ResolutionSelector')).ResolutionSelector.input.required.aspect_ratio;
          editRatios=Array.isArray(spec[0])?spec[0]:spec[1].options;
        }
        if((d.ratioMode||'auto')==='auto'){
          const source=need(d.image,'편집할 이미지');
          const size=await measureImageSize(source);
          d.canvasRatio=closestEditRatio(size.width,size.height,editRatios);
        }else d.canvasRatio=migrateEditRatio(d.canvasRatio,editRatios);
      }
      setPrepStatus(job,'writer',normalizeWriterBackend(d)==='gemma4'
        ?'Gemma4로 편집 지시를 영문화하는 중…'
        :(d.writingStyle==='faithful'?'편집 지시를 담백히 영문으로 옮기는 중…':'편집 지시를 영문으로 구체화하는 중…'));
      const english=await enrichEditInstruction(d);
      d.english=english;
      if(preview){
        setDraft('english',english,'edit');
        if(job){job.status='완료';job.prep=null;job.english=english;job.preview=true;save()}
        if(mode===k){message('영문 지시를 정리했습니다.');showResult()}
        return;
      }
    }
    if(item.cancel)throw Object.assign(Error('준비를 취소했습니다.'),{cancelled:true});
    setPrepStatus(job,'prompt','생성 대기열에 넣는 중…');
    const brief=d.prompt||(k==='image'&&(d.fixedConditions||d.image))||(k==='image_h3'&&d.sheet)||'';
    const eng=d.editEngine||editEngine();
    const targets=k==='image'?(preview?['65']:['9','65']):k==='image_h3'?['9']:k==='edit'?[EDIT_ENGINES[eng].save]:k==='tools'?['192']:({video:['29'],extend:['14','37','39']})[k];
    const graph=graphFor(k,k==='edit'?{...d,prompt:d.english||d.prompt}:d);
    if(k==='image'&&d.english&&normalizeWriterBackend(d)==='gemma4')injectPrewrittenImagePrompt(graph,d,d.english);
    if((k==='video'||k==='extend')&&d.queueWriter)await attachQueuedWriter(graph,k,d);
    applyProjectOutputPrefix(graph);
    const extra={phone_studio_brief:String(brief||'').trim().slice(0,100),
      ...(k==='image'?{phone_studio_prompt_reuse:true}:{}),
      ...(k==='edit'?{phone_studio_edit_engine:eng,phone_studio_edit_english:(d.english||'').slice(0,200)}:{})};
    const result=await api('/prompt',{method:'POST',headers:{'Content-Type':'application/json'},signal:AbortSignal.timeout(60000),
      body:JSON.stringify({prompt:graph,client_id:uuid(),extra_data:extra,partial_execution_targets:targets})});
    if(job){
      job.id=result.prompt_id;job.status='대기 중';job.prep=null;job.english=k==='edit'?d.english:job.english;
      job.brief=String(brief||'').trim().slice(0,100);job.title=studioJobTitle(k,d);
    }
    save();
    if(mode===k)message(preview?'영문 프롬프트 미리보기를 요청했습니다.':'생성 대기열에 넣었습니다. 다른 화면에서도 진행 상태를 확인할 수 있습니다.');
    poll();refreshQueue();
  }finally{
    if(prepActive===item)prepActive=null;
  }
}
async function pumpPrepQueue(){
  if(prepPumping)return;
  prepPumping=true;
  try{
    while(prepQueue.length){
      const item=prepQueue.shift();
      const job=jobs.find(j=>j.id===item.id);
      try{
        await runStudioQueuedJob(item);
      }catch(err){
        if(job){
          job.status=err.cancelled?'취소됨':'실패';
          job.prep=null;
          job.error=err.cancelled?(err.message||'준비를 취소했습니다.'):studioSubmitError(err);
          save();
        }
        if(mode===item.k){message(job?.error||studioSubmitError(err));showResult()}
        renderQueue();
      }
    }
  }finally{prepPumping=false;renderQueue()}
}
function enqueueStudioJob(k,d,preview=false){
  const id='prep-'+uuid();
  const brief=d.prompt||(k==='image'&&(d.fixedConditions||d.image))||(k==='image_h3'&&d.sheet)||(k==='tools'&&(d.video||d.sheet))||'';
  const job={id,k,preview,when:Date.now(),status:'처리 중',prep:'queued',title:studioJobTitle(k,d),
    brief:String(brief||'').trim().slice(0,100)};
  const snap=JSON.parse(JSON.stringify(d));
  if(k==='edit')snap.editEngine=editEngine();
  prepQueue.push({id,k,d:snap,preview,cancel:false});
  jobs.unshift(job);jobs.splice(40);save();
  message('접수했습니다. 작성·준비·생성은 대기열에서 순서대로 처리합니다. 바로 다음 작업을 넣을 수 있습니다.');
  draw();showResult();renderQueue();
  void pumpPrepQueue();
  return id;
}
async function submitStudio(preview=false){
  const k=mode,d={...drafts[k]},photo=k==='image'&&d.branch==='1';
  if(k==='writer'){
    if(locked.has(k)||Array.from(filesPending).some(key=>key.startsWith(k+':')))return;
    locked.add(k);draw();message('PC에서 프롬프트를 작성하고 있습니다…');
    try{
      const text=d.engine==='qwen_image'?await writeQwenImageInstruction(d,{owner:'writer'})
        :d.engine==='gemma4_image'?await writeGemmaImageFromWriter(d,{owner:'writer'})
        :await writePrompt(d);
      drafts.writer.pcAtLastWrite=drafts.writer.pcResult?.completed_at??0;
      selectedWriterResult=null;setDraft('written',text,k);if(k===mode)message('프롬프트를 작성했습니다.');
    }catch(err){if(mode===k)message(studioSubmitError(err))}
    finally{setDraft('pendingWriter',null,'writer');locked.delete(k);if(mode===k)draw()}
    return;
  }
  if(Array.from(filesPending).some(key=>key.startsWith(k+':')))return;
  if(k==='edit'&&!d.image){message('편집할 이미지를 선택하세요.');return}
  if(k==='image_h3'&&d.branch!=='text'&&!d.sheet){message('캐릭터 시트를 선택하세요.');return}
  if(k==='image_h3'&&d.branch==='text'&&!d.prompt.trim()){message('장면 설명을 입력하세요.');return}
  if(k==='tools'){
    if(!d.video){message('고칠 영상을 선택하세요.');return}
    if(!d.sheet){message('얼굴 사진 또는 캐릭터 시트를 선택하세요.');return}
    enqueueStudioJob(k,d,preview);
    return;
  }
  if(!photo&&!d.prompt.trim()&&!(k==='image'&&d.fixedConditions.trim())){message(k==='edit'?'편집 지시를 입력하세요.':'장면 설명이나 고정 조건을 입력하세요.');return}
  // Preview still needs the written English on this screen — run through the same queue so submit stays free.
  enqueueStudioJob(k,d,preview);
}
async function sendMedia(item,k,target){
  const data=await post('/mobile/use-output',{name:item.name});await openMode(k);selectMedia(k,target,data.name,item.name.split('/').pop());
  if(k==='video')setDraft('branch','ref',k);
  if(k==='extend'&&target==='sheet')setDraft('withoutSheet',false,k);
  if($('#panel').open)$('#panel').close();draw();message('선택한 결과를 입력에 넣었습니다.');
}
async function useAsStoryPhoto(item,slot){
  await sendMedia(item,'video',slot);
  const d=drafts.video;
  if(slot==='image')setDraft('frameUse',d.last?'both':'first','video');
  else setDraft('frameUse',d.image?'both':'last','video');
  draw();
  message(slot==='image'?'이전 사진 칸에 넣었습니다.':'이후 사진 칸에 넣었습니다.');
}
const detailRequests=new Set();
async function detailAction(container,name,jobId){
  // Keep the availability check tied to this particular preview, including after navigation.
  const host=el('div');container.append(host);
  jobId??=jobs.find(j=>j.items?.some(i=>i.type==='output'&&i.name===name))?.id;
  let plan;
  try{plan=await api('/mobile/krea-detail?'+new URLSearchParams({name,job:jobId||''}))}
  catch{host.remove();return}
  if(!plan.available||!host.isConnected){host.remove();return}
  const status=el('span',plan.fallback?'원래 영문 프롬프트가 없어 구도·색을 유지하는 보정 지시를 사용합니다.':'현재 해상도 유지 · 디노이즈 0.15','hint');
  status.setAttribute('role','status');
  const action=button('디테일 +12스텝',async()=>{
    if(detailRequests.has(name))return;
    detailRequests.add(name);action.disabled=true;
    try{
      const reply=await post('/prompt',{prompt:plan.prompt,client_id:uuid(),partial_execution_targets:['9'],
        extra_data:{phone_studio_brief:('디테일 +12스텝 · '+name.split('/').pop()).slice(0,100)}});
      jobs.unshift({id:reply.prompt_id,k:'image',when:Date.now(),status:'대기 중',detailSource:name});jobs.splice(40);save();
      action.textContent='보정 접수됨';status.textContent='작업 현황에서 진행 상태와 새 결과를 볼 수 있습니다.';
      if(mode==='image')showResult();poll();
    }catch(e){action.disabled=false;status.textContent=e.message}
    finally{detailRequests.delete(name)}
  });
  host.className='actions';host.append(action,status);
}
function resultItem(container,item,jobId){
  const type=item.type||'output',url=view(item.name,type),asset=el(item.video?'video':'img');asset.src=url;
  const hint=el('p','','hint');hint.hidden=true;
  asset.onerror=()=>{hint.hidden=false;hint.textContent=item.video?'영상 파일이 이동되었거나 브라우저에서 재생할 수 없는 형식입니다.':'이미지를 열 수 없습니다. PC에 파일이 남아 있는지 확인하세요.'};
  if(item.video){asset.controls=true;asset.playsInline=true;asset.preload='metadata';
    if(type==='output'&&/\.(mp4|webm|mkv|mov)$/i.test(item.name))asset.poster=outputThumb(item.name)
  }else{asset.alt=item.name.split('/').pop();asset.loading='lazy'}
  asset.className='preview';container.append(el('h3',item.label),asset);const actions=el('div',undefined,'actions');
  if(type==='output'&&/\.(mp4|webm|mkv|mov)$/i.test(item.name))actions.append(
    button('이 영상 이어가기',()=>sendMedia(item,'extend','video')),
    button('Face Fix에 넣기',()=>sendMedia(item,'tools','video')));
  else if(type==='output'&&/\.(jpg|jpeg|png|webp)$/i.test(item.name))actions.append(
    button('이전 사진으로',()=>useAsStoryPhoto(item,'image')),
    button('이후 사진으로',()=>useAsStoryPhoto(item,'last')),
    button('편집에 사용',()=>sendMedia(item,'edit','image')),
    button('영상 시트로 사용',async()=>{await sendMedia(item,'video','sheet');setDraft('branch','ref','video');setDraft('useSheet',true,'video');draw()}),
    button('이어가기 시트로 사용',()=>sendMedia(item,'extend','sheet')),
    button('H3 시트로 사용',()=>sendMedia(item,'image_h3','sheet')),
    button('Face Fix 시트로',()=>sendMedia(item,'tools','sheet')));
  const a=el('a','파일 열기','download');a.href=url;a.target='_blank';a.rel='noopener';actions.append(a);container.append(hint,actions);
  if(type==='output'&&!item.video)detailAction(container,item.name,jobId);
}
const outputThumb=name=>'/mobile/preview/thumb?'+new URLSearchParams({root:'output',path:name});
function mediaResult(file){
  if(!file||typeof file.filename!=='string'||!['output','temp'].includes(file.type))return null;
  const name=[file.subfolder,file.filename].filter(Boolean).join('/').replaceAll('\\','/');
  const video=/\.(mp4|webm|mov|mkv|m4v|avi|ogv)$/i.test(name);
  if(!video&&!/\.(png|jpe?g|webp|gif|avif|bmp|tiff?)$/i.test(name))return null;
  return {name,video,type:file.type,label:file.filename};
}
function jobMedia(outputs,modeKey){
  const seen=new Set(),items=[];
  const preferred=({image:['9'],image_h3:['9'],edit:['14','8','9'],video:['29'],extend:['39','37','14'],tools:['192']})[modeKey]||[];
  for(const id of new Set([...preferred,...Object.keys(outputs||{})])){
    for(const files of Object.values(outputs?.[id]||{})){
      if(!Array.isArray(files))continue;
      for(const file of files){
        const item=mediaResult(file);if(!item)continue;
        const key=item.type+'/'+item.name;if(seen.has(key))continue;seen.add(key);
        if(modeKey==='extend'&&preferred.includes(id))item.label=({'39':'이어 붙인 영상','37':'새 구간','14':'시작 프레임'})[id]+' · '+item.label;
        items.push(item);
      }
    }
  }
  return items;
}
function jobSettings(job){
  const graph=job.workflow?.prompt||{},outputs=job.outputs||{},memo=new Map();
  const isLink=v=>Array.isArray(v)&&v.length===2&&Object.hasOwn(graph,v[0])&&Number.isInteger(v[1]);
  function literal(v){
    if(!isLink(v))return v;
    const {class_type:type,inputs:p}=graph[v[0]];
    if(/^(easy (int|string|boolean)|Primitive(Int|StringMultiline|Float|Boolean))$/.test(type))return p.value;
    if(type==='KreaVRAMAutoSwitch'&&p.mode?.startsWith('Force Index '))return Number(p.mode.slice(-1));
    if(type==='H3ContinuationConditioning'&&v[1]===2){
      const sheet=graph[p.sheet?.[0]]?.inputs;
      if(sheet)return Number(!sheet.without_sheet||p.background!==noBackground);
    }
    if(/^H3Direct(POV|Video)/.test(type)){
      if(v[1]===5)return Number(!!p.pov);
      if(v[1]===2)return Number(!p.pov&&p.mode==='Reference → 영상'&&!!(p.person||p.background));
    }
  }
  // Walk back from recorded outputs. An unresolved automatic switch only proves its common inputs.
  function trace(id,slot){
    const key=id+':'+slot;
    if(memo.has(key))return memo.get(key);
    const used=new Set([key]);memo.set(key,used);
    const {class_type:type,inputs:p}=graph[id];
    let links=Object.values(p).filter(isLink);
    if(type==='H3ContinuationSheet'&&(p.without_sheet||![redrawPortrait,newSheet].includes(p.sheet))){
      // An automatic match may already have supplied a sheet from disk.
      links=[p.video,p.person].filter(isLink);
    }
    if(type==='easy anythingIndexSwitch'){
      const index=literal(p.index),selected=p['value'+index];
      links=isLink(p.index)?[p.index]:[];
      if(index!==undefined){if(isLink(selected))links.push(selected)}
      else{
        const branches=Object.entries(p).filter(([name])=>/^value\d+$/.test(name))
          .map(([,v])=>isLink(v)?trace(...v):new Set());
        for(const item of branches[0]||[])if(branches.every(s=>s.has(item)))used.add(item);
      }
    }
    for(const link of links)for(const item of trace(...link))used.add(item);
    return used;
  }
  const used=new Map();
  for(const id of Object.keys(outputs).filter(id=>graph[id])){
    for(const key of trace(id,-1)){
      const split=key.lastIndexOf(':'),node=key.slice(0,split);
      if(!used.has(node))used.set(node,new Set());
      used.get(node).add(Number(key.slice(split+1)));
    }
  }
  const assets={모델:[],CLIP:[],VAE:[],LoRA:[]},prompts=[];
  function add(kind,name){if(typeof name==='string'&&name.trim()&&!assets[kind].includes(name))assets[kind].push(name)}
  function addPrompt(label,value){
    if(typeof value==='string'&&value.trim()&&!prompts.some(p=>p.text===value))prompts.push({label,text:value});
  }
  for(const [id,slots] of used){
    const {class_type:type,inputs:p}=graph[id];
    add('모델',p.unet_name);
    if(p.ckpt_name){
      if(slots.has(0))add('모델',p.ckpt_name);
      if(slots.has(1))add('CLIP',p.ckpt_name+' (내장)');
      if(slots.has(2))add('VAE',p.ckpt_name+' (내장)');
    }
    for(const [name,value] of Object.entries(p))if(/^clip_name\d*$/.test(name))add('CLIP',value);
    add('VAE',p.vae_name);
    if(type==='ModelPatchLoader')add('모델',p.name);
    if(type==='SeedVR2LoadDiTModel')add('모델',p.model);
    if(type==='SeedVR2LoadVAEModel')add('VAE',p.model);
    if(type.startsWith('AILab_QwenVL')&&typeof p.model_name==='string')add('모델',p.model_name+' (프롬프트 작성)');
    if(type==='H3QueuedPromptWriter'){
      add('모델',p.model_id+' (Writer)');addPrompt('입력한 행동',literal(p.brief));
      addPrompt('Writer가 영상에 전달한 프롬프트',outputs[id]?.text?.[0]);
    }
    if(type==='H3QueuedImagePromptWriter'){
      addPrompt('입력한 장면',literal(p.brief));
      addPrompt('Gemma4가 이미지에 전달한 프롬프트',outputs[id]?.text?.[0]);
    }
    if(type==='MiniMaxH3ImageConditioning')addPrompt('이미지 프롬프트',literal(p.prompt));
    if(p.lora_name){
      const strength=literal(p.strength_model??p.strength),clip=literal(p.strength_clip);
      const weights=clip===undefined?(strength>0?String(strength):''):
        [strength>0?'모델 '+strength:'',clip>0?'CLIP '+clip:''].filter(Boolean).join(' · ');
      if(weights&&typeof p.lora_name==='string')add('LoRA',p.lora_name+' · '+weights);
    }
    if(type==='PreviewAny'&&isLink(p.source)&&Array.isArray(outputs[id]?.text))
      addPrompt('영문 프롬프트',outputs[id].text.filter(t=>typeof t==='string').join('\n'));
    if(/^H3Direct(POV|Video)/.test(type)||['MiniMaxH3ImageToVideo','H3ContinuationConditioning'].includes(type))addPrompt('입력 프롬프트',literal(p.prompt));
    if(type==='QwenEndFrameTranslate')addPrompt('입력 프롬프트',p.manual_translation||literal(p.edit_request));
  }
  if(!prompts.length){
    for(const id of used.keys()){
      const {class_type:type,inputs:p}=graph[id];
      if(type==='AILab_QwenVL_PromptEnhancer')addPrompt('입력 프롬프트',literal(p.prompt_text));
      if(['KSampler','KreaSheetKSampler'].includes(type)&&isLink(p.positive)){
        const encoder=graph[p.positive[0]];
        if(['CLIPTextEncode','KreaSheetTextEncode'].includes(encoder.class_type))addPrompt('생성 프롬프트',literal(encoder.inputs.text));
      }
    }
  }
  let editableLoras=null;
  const k=graph[4]?.class_type==='H3DirectPOVConditioning'?'video':
    graph[42]?.class_type==='easy anythingIndexSwitch'&&['SaveVideo','H3ContinuationSaveVideo'].includes(graph[39]?.class_type)?'extend':
    graph[22]?.class_type==='ConditioningKrea2Rebalance'&&graph[9]?.class_type==='SaveImage'?'image':null;
  if(k&&jobMedia(outputs,k).length){
    const pov=k==='video'&&!!graph[4].inputs.pov,ids=k==='extend'&&!graph[51]?[24]:loraSlots(k,pov);
    if(ids.every(id=>graph[id]?.class_type==='LoraLoaderModelOnly'&&typeof graph[id].inputs.lora_name==='string'&&Number.isFinite(graph[id].inputs.strength_model))){
      const values={};for(const id of ids){
        values['lora'+id]=graph[id].inputs.lora_name;values['strength'+id]=graph[id].inputs.strength_model;
      }
      if(k==='extend'&&!graph[51])for(const id of [51,52,53])values['strength'+id]=0;
      editableLoras={k,pov,values};
    }
  }
  return {assets,prompts,editableLoras};
}
async function editResultLoras({k,pov,values}){
  await openMode(k);
  if(mode!==k||!drafts[k]||!configs[k])return;
  if(k==='video'){
    drafts[k].pov=pov?'on':'off';
    if(pov)drafts[k].branch='ref';
  }
  Object.assign(drafts[k],values);save();draw();
  if($('#panel').open)$('#panel').close();
  const editor=$('#fields .lora-editor');editor.open=true;
  editor.querySelector('summary').focus();editor.scrollIntoView({block:'center'});
  message('이 결과의 LoRA를 다음 생성에 불러왔습니다.');
}
function resultDetails(container,settings,english){
  for(const [label,values] of Object.entries(settings?.assets||{})){
    if(!values.length)continue;
    const group=el('div',undefined,'result-setting');group.append(el('strong',label));
    for(const value of values)group.append(el('span',value));container.append(group);
  }
  if(settings?.editableLoras)container.append(button('이 결과의 LoRA로 다음 생성 준비',()=>editResultLoras(settings.editableLoras)));
  const prompts=settings?.prompts?.length?settings.prompts:(english?[{label:'영문 프롬프트',text:english}]:[]);
  if(prompts.length){
    const details=el('details');details.append(el('summary','프롬프트 보기'));
    for(const p of prompts)details.append(el('strong',p.label),el('p',p.text,'written'));
    container.append(details);
  }
}
const requestedSettings=new Set();
async function restoreResultSettings(j){
  if(j.settings?.editableLoras!==undefined||j.status!=='완료'||requestedSettings.has(j.id))return;
  requestedSettings.add(j.id);
  try{
    j.settings=jobSettings(await api('/api/jobs/'+encodeURIComponent(j.id)));save();
    if(mode===j.k)showResult();
  }catch{/* Previously saved media remains viewable if its PC record has expired. */}
}
let fetchingWriterResult=false,selectedWriterResult=null,resultBrowseId=null;
async function syncLatestWriter(){
  if(mode!=='writer'||document.hidden||fetchingWriterResult)return;
  fetchingWriterResult=true;
  try{
    const {result}=await api('/h3studio/latest-result',{cache:'no-store',signal:AbortSignal.timeout(7000)});
    if(!result?.prompt||!Number.isFinite(result.completed_at))return;
    const prior=drafts.writer.pcResult;
    if(prior?.completed_at===result.completed_at&&prior.prompt===result.prompt)return;
    if(drafts.writer.written&&drafts.writer.pcAtLastWrite===undefined)
      drafts.writer.pcAtLastWrite=prior?.completed_at??result.completed_at;
    setDraft('pcResult',result,'writer');selectedWriterResult=null;
    if(mode==='writer')showResult();
  }catch{/* Keep the last readable result while the PC is unreachable. */}
  finally{fetchingWriterResult=false}
}
function showResult(){
  const r=$('#result');r.replaceChildren();if(mode==='writer'){
    const d=drafts.writer,pc=d?.pcResult,local=d?.written,both=!!(pc&&local&&pc.prompt!==local);
    const usePC=!!pc&&(!local||pc.prompt===local||(selectedWriterResult?selectedWriterResult==='pc':
      d.pcAtLastWrite!==undefined&&pc.completed_at>d.pcAtLastWrite));
    const text=usePC?pc.prompt:local;
    $('#writer-result-link').hidden=!text;if(!text)return;
    r.append(el('h2',usePC?'PC에 저장된 최근 프롬프트':'작성한 프롬프트'),el('p',text,'written'));
    if(both)r.append(button(usePC?'이 기기에 남은 프롬프트 보기':'PC에 저장된 최근 프롬프트 보기',()=>{
      selectedWriterResult=usePC?'local':'pc';showResult();
    }));
    for(const [k,label] of [['video','영상 생성에 사용'],['extend','이어가기에 사용']])r.append(button(label,async()=>{await openMode(k);setDraft('prompt',text);draw()}));return}
  if(mode==='edit'&&drafts.edit?.english){
    r.append(el('h2','영문 편집 지시'),el('p',drafts.edit.english,'written'));
  }
  const recent=jobs.find(j=>j.k===mode&&j.preview);
  const owned=jobs.filter(j=>j.k===mode&&!j.preview);
  const done=owned.filter(job=>job.status==='완료'&&(job.items||[]).length);
  // Prefer completed/active work so a stale CUDA OOM failure does not sticky-dominate after refresh.
  let j=owned.find(job=>job.status==='완료')
    ||owned.find(job=>['대기 중','생성 중','처리 중'].includes(job.status))
    ||owned.find(job=>job.status==='실패'&&job.error&&Date.now()-job.when<120000);
  if(j?.status==='완료'&&done.length){
    j=done.find(job=>job.id===resultBrowseId)||j;
    resultBrowseId=j.id;
  }
  if(j){
    if(j.status==='완료'){
      const row=el('div',undefined,'result-title-row');
      row.append(el('h2','최근 결과'));
      if(done.length>1){
        const idx=Math.max(0,done.findIndex(job=>job.id===j.id));
        const nav=el('div',undefined,'result-nav');
        const previous=button('이전',()=>{resultBrowseId=done[Math.min(done.length-1,idx+1)].id;showResult()});
        const next=button('이후',()=>{resultBrowseId=done[Math.max(0,idx-1)].id;showResult()});
        previous.disabled=idx>=done.length-1;next.disabled=idx<=0;
        nav.append(previous,next);row.append(nav);
      }
      r.append(row);
    }else r.append(el('h2',j.status));
    if(j.error)r.append(el('p',j.error));
    if(['대기 중','생성 중','처리 중'].includes(j.status)){
      const box=el('div',undefined,'job-progress');box.id='job-progress';
      const progress=progressForJob(j.id);
      if(!progress)box.append(el('p',j.status==='생성 중'?'실행 중 · 단계 정보를 불러오는 중…':j.status==='처리 중'?'작성·준비 대기열에 있습니다…':'대기열 위치를 확인하는 중…','hint'));
      else if(progress.phase==='pending')box.append(el('p',(j.prep?'준비 대기 · ':'대기 순서 · ')+(progress.pendingIndex+1)+'번째','hint'));
      else appendStageProgress(box,progress.stages);
      r.append(box);
    }
    for(const i of j.items||[])resultItem(r,i,j.id);resultDetails(r,j.settings,j.english);restoreResultSettings(j);
  }
  if(recent){
    r.append(el('h2','영문 프롬프트 미리보기'));
    if(recent.status!=='완료')r.append(el('p',recent.error||recent.status,'hint'));
    resultDetails(r,recent.settings,recent.english);
  }
}
function openHistory(){
  const p=modal('작업 기록'),overview=el('div'),detail=el('div'),panel=$('#panel');let listScroll=0;
  p.append(overview,detail);overview.append(button('작업 현황으로',openJobs));if(!jobs.length){overview.append(el('p','이 기기에서 접수한 작업이 여기에 표시됩니다.'));return}
  const list=el('div',undefined,'list');for(const j of jobs){
    const label=j.preview?'영문 프롬프트 미리보기':j.detailSource?'디테일 +12스텝':modes[j.k][1];
    const row=button(label+' · '+j.status+' · '+new Date(j.when).toLocaleTimeString('ko',{hour:'2-digit',minute:'2-digit'}),async()=>{
      if(!overview.hidden)listScroll=panel.scrollTop;overview.hidden=true;detail.replaceChildren();panel.scrollTop=0;
      const back=button('전체 기록',()=>{detail.replaceChildren();overview.hidden=false;row.focus({preventScroll:true});panel.scrollTop=listScroll});
      const box=el('div');detail.append(back,resultTitleRow(label+' · '+j.status,resultNavigation(null,row)),box);back.focus();
      if(j.error)box.append(el('p',j.error));
      for(const i of j.items||[])resultItem(box,i,j.id);
      if(j.settings?.editableLoras===undefined&&j.status==='완료'){
        try{j.settings=jobSettings(await api('/api/jobs/'+encodeURIComponent(j.id)));save()}catch{/* Device history can outlive the PC record. */}
      }
      resultDetails(box,j.settings,j.english)});list.append(row)}overview.append(list);
}
function jobsScrollHost(){return desktopLayout.matches?$('#desktop-jobs'):$('#panel')}
function recentJobTitle(job){
  const own=jobs.find(j=>j.id===job.id);
  if(own?.detailSource)return '디테일 +12스텝';
  if(own)return modes[own.k][1];
  if(job.title)return job.title;
  if(job.status==='failed')return '실패한 작업';
  return mediaResult(job.preview_output)?.label||'작업 결과';
}
function jobThumbCover(job){
  const item=mediaResult(job.preview_output);
  const cover=el('span',job.status==='failed'?'실패':(item?.video?'▶':'보기'),'completed-cover');
  if(job.status==='failed')cover.classList.add('is-failed');
  if(item&&(item.type==='output'||!item.video)){
    const pic=el('img');pic.alt='';pic.loading='lazy';
    pic.src=item.type==='output'?outputThumb(item.name):view(item.name,item.type);
    pic.onerror=()=>pic.remove();cover.append(pic);
  }
  return cover;
}
function archivedJobMedia(job){
  const files=Array.isArray(job?.archived_outputs)&&job.archived_outputs.length
    ?job.archived_outputs
    :(job?.preview_output?[job.preview_output]:[]);
  const seen=new Set(),items=[];
  for(const file of files){
    const item=mediaResult(file);if(!item)continue;
    const key=item.type+'/'+item.name;if(seen.has(key))continue;seen.add(key);
    items.push(item);
  }
  return items;
}
async function fillCompletedJob(contents,job){
  contents.textContent='결과를 불러오는 중…';
  try{
    const full=await api('/api/jobs/'+encodeURIComponent(job.id));
    const own=jobs.find(j=>j.id===job.id),graph=full.workflow?.prompt;
    const continuation=['SaveVideo','H3ContinuationSaveVideo'].includes(graph?.['39']?.class_type)&&graph?.['38']?.class_type==='ConcatenateVideo';
    const items=jobMedia(full.outputs,own?.k||(continuation?'extend':undefined));
    if(!contents.isConnected)return;
    contents.replaceChildren();
    const english=own?.english||(Array.isArray(full.outputs?.['65']?.text)?full.outputs['65'].text.join('\n'):'');
    for(const item of items)resultItem(contents,item,job.id);
    const settings=full.workflow?.prompt?jobSettings(full):own?.settings;
    if(!items.length&&!english&&!settings?.prompts?.length)contents.textContent='이 작업에 표시할 사진이나 영상이 없습니다.';
    resultDetails(contents,settings,english);
  }catch(e){
    const items=archivedJobMedia(job);
    if(!contents.isConnected)return;
    if(items.length){
      contents.replaceChildren();
      for(const item of items)resultItem(contents,item,job.id);
      contents.append(el('p','PC 작업 기록이 사라져 보관된 미리보기를 표시합니다.','hint'));
      return;
    }
    contents.textContent=e.message+' · 저장된 사진이나 영상에서도 파일을 확인할 수 있습니다.';
  }
}
function fillFailedJob(contents,job){
  const err=job.execution_error||{};
  const reason=String(err.exception_message||err.exception_type||'상세 오류가 기록되지 않았습니다.').trim();
  const node=[err.node_id!=null?'#'+err.node_id:'',err.node_type||''].filter(Boolean).join(' ').trim();
  contents.replaceChildren();
  contents.append(el('p',reason,'failure-reason'));
  if(node)contents.append(el('p','노드 · '+node,'hint'));
  contents.append(el('p','작업 ID · '+job.id,'hint'));
}
function openCompleted(){
  const panel=$('#panel'),body=modal('완료된 작업'),overview=el('div'),detail=el('div');
  const archives=el('div',undefined,'actions'),list=el('div',undefined,'completed-list'),status=el('p','','hint');
  const more=button('이전 작업 더 보기',load),seen=new Set();let offset=0,busy=false,listScroll=0;
  archives.append(button('저장된 사진',()=>library(null,'image','저장된 사진',true)),button('저장된 영상',()=>library(null,'video','저장된 영상',true)));
  const heading=el('div',undefined,'dialog-head'),refresh=button('새로고침',()=>{if(!busy){seen.clear();offset=0;list.replaceChildren();load()}});
  heading.append(el('h3','과거 기록 · 작업별 결과'),refresh);
  status.setAttribute('role','status');overview.append(button('작업 현황으로',openJobs),archives,heading,list,status,more);
  body.append(overview,detail);panel.scrollTop=0;
  async function inspect(job,opener){
    if(!overview.hidden)listScroll=panel.scrollTop;
    overview.hidden=true;detail.replaceChildren();panel.scrollTop=0;
    const back=button('완료 목록으로',()=>{detail.replaceChildren();overview.hidden=false;opener.focus({preventScroll:true});panel.scrollTop=listScroll});
    const nav=resultNavigation(null,opener,()=>!more.hidden,load);
    const contents=el('div');detail.append(back,resultTitleRow('최근 결과',nav),contents);back.focus();
    await fillCompletedJob(contents,job);
  }
  async function load(){
    if(busy)return;busy=true;more.disabled=refresh.disabled=true;status.textContent='과거 완료 기록을 불러오는 중…';
    try{
      const page=await api('/api/jobs?'+new URLSearchParams({status:'completed',sort_by:'created_at',sort_order:'desc',offset,limit:24}));
      if(!list.isConnected)return;
      for(const job of page.jobs){
        if(!job.outputs_count||seen.has(job.id))continue;seen.add(job.id);
        const row=button('',()=>inspect(job,row)),caption=el('span');
        row.className='completed-row';
        const when=job.execution_end_time||job.create_time;
        caption.append(el('strong',recentJobTitle(job)),
          el('small',[when?new Date(when).toLocaleString('ko',{month:'numeric',day:'numeric',hour:'2-digit',minute:'2-digit'}):'','결과 '+job.outputs_count+'개',job.id.slice(0,8)].filter(Boolean).join(' · ')));
        row.append(jobThumbCover(job),caption);list.append(row);
      }
      offset+=page.jobs.length;more.hidden=!page.pagination.has_more||!page.jobs.length;more.textContent='이전 작업 더 보기';
      status.textContent=list.childElementCount?'':'현재 PC 작업 기록에 결과가 없습니다. 저장된 파일은 위에서 열 수 있습니다.';
      return true;
    }catch(e){status.textContent=e.message;more.hidden=false;more.textContent='다시 불러오기'}
    finally{busy=false;more.disabled=refresh.disabled=false}
  }
  load();
}
let queueRequest=null, liveQueue=null, queueOffline=false;
const cancelling=new Set();
let retryDb,retryRows=[],retryUnavailable=false;
function retryStore(){
  return retryDb??=new Promise((resolve,reject)=>{
    const req=indexedDB.open('phone-studio-retry',1);
    req.onupgradeneeded=()=>req.result.createObjectStore('jobs',{keyPath:'id'});
    req.onsuccess=()=>resolve(req.result);req.onerror=()=>{retryDb=null;reject(req.error)};
  });
}
async function retryRecords(operation,write=false){
  const db=await retryStore();
  return new Promise((resolve,reject)=>{
    const tx=db.transaction('jobs',write?'readwrite':'readonly'),req=operation(tx.objectStore('jobs'));
    tx.oncomplete=()=>resolve(req?.result);tx.onerror=tx.onabort=()=>reject(tx.error||Error('취소 기록을 저장할 수 없습니다.'));
  });
}
// Compare the stored phase in the same transaction so two tabs cannot submit the same retry.
async function changeRetry(id,from,to){
  let changed=false;
  await retryRecords(store=>{
    const get=store.get(id);get.onsuccess=()=>{
      const row=get.result;if(!row||row.phase!==from)return;
      if(to)store.put({...row,phase:to,updated:Date.now()});else store.delete(id);
      changed=true;
    };
  },true);
  return changed;
}
let historyStamp,latestFinished={};
async function lastFinished(){
  const page=await api('/api/jobs?status=completed,failed,cancelled&limit=1',{cache:'no-store'});
  const newest=page.jobs[0],count=page.pagination.total;
  const stamp=[count,newest?.id,newest?.execution_end_time].join('/');
  // Jobs are listed by submission time. Queue priority can make the last execution a different job.
  if(stamp!==historyStamp||count>=10000){
    const history=await api('/history?max_items=1',{cache:'no-store'}),id=Object.keys(history)[0];
    latestFinished={id,interrupted:history[id]?.status?.messages?.some(([event])=>event==='execution_interrupted')};
    historyStamp=stamp;
  }
  return latestFinished;
}
async function retrySnapshot(q){
  const rows=await retryRecords(store=>store.getAll());
  if(!rows.length)return [];
  const last=await lastFinished(),latest=last.id;
  const visible=[];
  for(const row of rows){
    const running=q.running.some(j=>j.id===row.id),pending=q.pending.some(j=>j.id===row.id);
    const doneWithoutCancel=latest===row.id&&!last.interrupted;
    const expired=q.running.some(j=>!row.allowed.includes(j.id))||(latest&&!row.allowed.includes(latest));
    if(row.phase==='sending'){
      // Recover the acknowledgement if the connection closed after submission.
      if(q.running.concat(q.pending).some(j=>j.id===row.retryId)||latest===row.retryId){
        rememberRetry(row,row.retryId);await changeRetry(row.id,'sending',null);continue;
      }
    }
    if(expired||doneWithoutCancel){await changeRetry(row.id,row.phase,null);continue}
    if(row.phase==='sending'){
      if(Date.now()-row.updated<90000){visible.push({...row,waiting:true});continue}
      await changeRetry(row.id,'sending','ready');row.phase='ready';
    }
    if(row.phase==='requesting'&&(pending||running)){
      if(Date.now()-row.updated>30000)await changeRetry(row.id,'requesting',null);
      continue;
    }
    if(!running&&!pending&&row.phase!=='ready'){
      if(!await changeRetry(row.id,row.phase,'ready'))continue;
      row.phase='ready';
    }
    visible.push({...row,waiting:running||pending});
  }
  return visible;
}
function rememberRetry(row,id){
  if(!row.kind||jobs.some(j=>j.id===id))return;
  jobs.unshift({id,k:row.kind,preview:row.preview,when:Date.now(),status:'대기 중'});jobs.splice(40);save();poll();
}
async function resumeJob(id){
  const feedback=t=>{if($('#queue-notice'))$('#queue-notice').textContent=t};
  try{
    const q=await api('/mobile/queue',{cache:'no-store'});
    const row=(await retrySnapshot(q)).find(j=>j.id===id&&!j.waiting&&j.phase==='ready');
    if(!row||!await changeRetry(id,'ready','sending')){feedback('이미 재개했거나 다음 작업이 시작됐습니다.');return}
    let result;
    try{
      const response=await fetch('/prompt',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(row.payload)});
      if(!response.ok){
        await changeRetry(id,'sending','ready');
        const body=await response.json().catch(()=>({}));throw Error(body.error?.message||'PC가 작업을 접수하지 못했습니다.');
      }
      result=await response.json();
    }catch(error){feedback(error.message);return}
    await changeRetry(id,'sending',null);
    rememberRetry(row,result.prompt_id);
    feedback('취소 당시 설정으로 작업을 다시 접수했습니다.');
  }catch(e){feedback(e.message)}finally{await queueRequest;await refreshQueue()}
}
const desktopLayout=matchMedia('(min-width: 1024px)');
function openJobs(){
  if(desktopLayout.matches){
    if($('#panel').open)$('#panel').close();
    $('#desktop-jobs-title').focus();
    return;
  }
  buildJobs(modal('작업 현황'));
}
function buildJobs(p){
  const overview=el('div');overview.id='queue-overview';
  const detail=el('div');detail.id='queue-detail';detail.hidden=true;
  const notice=el('p','','queue-notice');
  notice.id='queue-notice';notice.setAttribute('role','status');
  const running=el('div'),pending=el('ol',undefined,'queue-list');
  running.id='queue-running';pending.id='queue-pending';
  const pendingTitle=el('h3','대기 순서');pendingTitle.id='queue-title';
  const writer=el('p','','hint');writer.id='queue-writer';writer.hidden=true;
  const completed=button('완료된 작업 보기',openCompleted);completed.className='completed-open';
  completed.title='이번 세션이 아닌 과거 PC 완료 기록';
  const stopped=el('div');stopped.id='queue-stopped';
  const recent=el('section');recent.id='queue-recent';recent.dataset.limit='12';recent.dataset.days=recentDays();
  const recentList=el('div',undefined,'completed-list');recentList.id='queue-recent-list';
  const recentStatus=el('p','불러오는 중…','hint');recentStatus.id='queue-recent-status';recentStatus.setAttribute('role','status');
  const older=button('이전 결과 더 보기',()=>{recent.dataset.limit=String(Number(recent.dataset.limit)+12);refreshRecentResults()});
  older.id='queue-recent-more';older.hidden=true;
  const filters=el('fieldset',undefined,'recent-days');filters.id='queue-recent-days';
  filters.append(el('legend','기간'));
  for(const [value,label] of RECENT_DAY_OPTIONS){
    const choice=el('label');
    const radio=el('input');radio.type='radio';radio.name='recent-days';radio.value=value;
    radio.checked=value===recent.dataset.days;
    radio.onchange=()=>{
      recent.dataset.days=setRecentDays(value);
      recent.dataset.limit='12';
      delete recentList.dataset.snapshot;
      refreshRecentResults();
    };
    choice.append(radio,document.createTextNode(label));filters.append(choice);
  }
  recent.append(el('h3','최근 결과 · 실패와 완료'),el('p','선택한 기간의 완료·실패 결과를 새로고침 후에도 유지합니다. 기본은 최근 3일입니다.','hint'),filters,recentList,recentStatus,older);
  overview.append(completed,notice,el('h3','진행 중'),running,writer,stopped,pendingTitle,pending,recent,button('이 기기의 작업 기록',openHistory));
  p.append(overview,detail);
  renderQueue();refreshQueue();refreshWriterStatus();
}
function openQueueDetail(opener,title,fill,{gallery=false}={}){
  const overview=$('#queue-overview'),detail=$('#queue-detail'),host=jobsScrollHost();
  if(!overview||!detail)return;
  const scroll=host?.scrollTop||0;
  overview.hidden=true;detail.hidden=false;detail.replaceChildren();
  if(host)host.scrollTop=0;
  const back=button('작업 현황으로',()=>{
    detail.replaceChildren();detail.hidden=true;overview.hidden=false;
    opener?.focus({preventScroll:true});if(host)host.scrollTop=scroll;
  });
  // Back alone; gallery prev/next sit on the same row as「최근 결과」.
  const older=$('#queue-recent-more');
  const contents=el('div');
  detail.append(back);
  if(gallery){
    const nav=resultNavigation(null,opener,()=>Boolean(older&&!older.hidden),async()=>{
      if(!older||older.hidden)return false;
      const list=$('#queue-recent-list');
      const before=list?.childElementCount||0;
      older.click();
      for(let i=0;i<50;i++){
        await new Promise(resolve=>setTimeout(resolve,40));
        if((list?.childElementCount||0)>before)return true;
        if(older.hidden)return false;
      }
      return (list?.childElementCount||0)>before;
    },{skipFailed:true});
    detail.append(resultTitleRow('최근 결과',nav));
    if(title&&title!=='최근 결과')detail.append(el('p',title,'hint'));
    detail.append(contents);
  }else detail.append(el('h3',title),contents);
  back.focus();
  return fill(contents);
}
function fitWorkspace(){
  const rail=$('#desktop-jobs'), queue=$('#desktop-queue'), result=$('#result');
  if(desktopLayout.matches){
    if($('#panel-body #queue-running')){
      $('#panel-body').replaceChildren();
      $('#panel').close();
    }
    rail.hidden=false;
    rail.append(result);
    buildJobs(queue);
  }else{
    queue.replaceChildren();
    $('.editor').append(result);
    rail.hidden=true;
  }
}
let writerStatusBusy=false;
async function refreshWriterStatus(){
  const output=$('#queue-writer');if(!output||writerStatusBusy)return;
  writerStatusBusy=true;
  try{
    const state=await api('/h3studio/status',{cache:'no-store',signal:AbortSignal.timeout(8000)});
    output.hidden=!state.active_request_id;
    const phase=({loading_model:'모델 불러오는 중',generating:'프롬프트 작성 중',cancelling:'취소 처리 중'})[state.phase]||'처리 중';
    output.textContent=state.active_request_id?'H3 Prompt Writer · '+phase:'';
  }catch{output.hidden=false;output.textContent='H3 Prompt Writer 상태를 확인할 수 없습니다.'}
  finally{writerStatusBusy=false}
}
function jobCaption(j){return [j.brief,j.submitted?new Date(j.submitted).toLocaleTimeString('ko',{hour:'2-digit',minute:'2-digit'}):'',j.id.slice(0,8)].filter(Boolean).join(' · ')}
async function cancelJob(j,active=false){
  if(cancelling.has(j.id)||!window.confirm(j.title+'\n'+jobCaption(j)+(active?'\n진행 중인 작업을 취소할까요?':'\n이 대기 작업을 취소할까요?')))return;
  cancelling.add(j.id);renderQueue();
  let feedback;
  try{
    const queue=await api('/queue',{cache:'no-store'}),item=queue[active?'queue_running':'queue_pending'].find(item=>item[1]===j.id);
    if(!item){feedback='작업 상태가 바뀌었습니다. 작업 현황을 확인하세요.';return}
    const latest=(await lastFinished()).id;
    const own=jobs.find(job=>job.id===j.id),retryId=uuid();
    const kind=own?.k||({'Krea 2 이미지 생성':'image','H3 영상 생성':'video','H3 영상 이어가기':'extend'})[j.title];
    const payload={prompt:item[2],partial_execution_targets:item[4],extra_data:item[3],client_id:uuid(),prompt_id:retryId};
    const row={...j,kind,preview:own?.preview??(kind==='image'&&item[4].length===1&&item[4][0]==='65'),
      allowed:[j.id,latest,...queue.queue_running.map(item=>item[1])],payload,retryId,phase:'requesting',updated:Date.now()};
    await retryRecords(store=>store.add(row),true);
    const accepted=active?(await post('/api/jobs/'+encodeURIComponent(j.id)+'/cancel',{})).cancelled:(await post('/mobile/queue/cancel',{id:j.id})).removed;
    if(!accepted){await changeRetry(j.id,'requesting',null);feedback='작업이 이미 끝났거나 대기열에서 빠졌습니다.';return}
    await changeRetry(j.id,'requesting',active?'stopping':'ready');
    feedback=active?'진행 중인 작업에 중지를 요청했습니다.':'선택한 대기 작업을 취소했습니다.';
    if(own&&!active){own.status='취소됨';save();if(mode===own.k)showResult()}
  }catch(e){feedback=e.message}
  finally{await queueRequest;await refreshQueue();cancelling.delete(j.id);renderQueue();if($('#queue-notice'))$('#queue-notice').textContent=feedback}
}
function renderQueue(){
  const header=$('#jobs'),running=$('#queue-running'),q=liveQueue;
  const prepPending=prepQueue.map(item=>{
    const own=jobs.find(j=>j.id===item.id);
    return {id:item.id,title:own?.title||studioJobTitle(item.k,item.d),brief:own?.brief||'',submitted:own?.when,prep:true,
      phase:own?.prep||'queued'};
  });
  const prepRunning=prepActive?[{
    id:prepActive.id,
    title:(jobs.find(j=>j.id===prepActive.id)?.title)||studioJobTitle(prepActive.k,prepActive.d),
    brief:jobs.find(j=>j.id===prepActive.id)?.brief||'',
    submitted:jobs.find(j=>j.id===prepActive.id)?.when,
    stages:[{name:({vram:'모델 메모리 정리',writer:'프롬프트 작성',prompt:'생성 대기열 접수',queued:'준비 중'})[jobs.find(j=>j.id===prepActive.id)?.prep]||'처리 중',value:0,max:0}],
    prep:true,
  }]:[];
  const runCount=(q?.running?.length||0)+prepRunning.length;
  const pendCount=(q?.pending?.length||0)+prepPending.length;
  header.textContent=queueOffline?'작업 현황 · 연결 확인':(runCount||pendCount)?'진행 '+runCount+' · 대기 '+pendCount:'작업 현황';
  header.setAttribute('aria-label','작업 현황 열기 · '+header.textContent);
  if(!running)return;
  const stopped=$('#queue-stopped');
  if(queueOffline&&!prepRunning.length&&!prepPending.length){stopped.replaceChildren();delete stopped.dataset.snapshot;running.textContent='PC 연결을 확인하는 중입니다.';delete running.dataset.snapshot;
    $('#queue-title').textContent='대기 순서';$('#queue-pending').replaceChildren();delete $('#queue-pending').dataset.snapshot;return}
  if(!q&&!prepRunning.length&&!prepPending.length){stopped.replaceChildren();delete stopped.dataset.snapshot;running.textContent='불러오는 중…';delete running.dataset.snapshot;
    $('#queue-title').textContent='대기 순서';$('#queue-pending').replaceChildren();delete $('#queue-pending').dataset.snapshot;return}
  const live=q||{running:[],pending:[]};
  const stopKey=JSON.stringify([retryUnavailable,...retryRows.map(j=>[j.id,j.waiting,j.phase])]);
  if(stopped.dataset.snapshot!==stopKey){
    stopped.dataset.snapshot=stopKey;stopped.replaceChildren();
    if(retryUnavailable)stopped.append(el('p','취소 기록을 확인할 수 없습니다. 브라우저 저장 공간과 PC 연결을 확인하세요.','hint'));
    if(retryRows.length)stopped.append(el('h3','취소한 작업'));
    for(const j of retryRows){
      const box=el('div',undefined,'queue-current'),again=button(j.waiting?(j.phase==='sending'?'재개 접수 중…':'중지 처리 중…'):'작업 다시 재개',()=>resumeJob(j.id));
      again.disabled=j.waiting;box.append(el('strong',j.title),el('small',jobCaption(j)),again);stopped.append(box);
    }
  }
  const runKey=JSON.stringify([live.running,prepRunning,stopKey,...cancelling]);
  if(running.dataset.snapshot!==runKey){
    running.dataset.snapshot=runKey;running.replaceChildren();
    if(!live.running.length&&!prepRunning.length)running.append(el('p','진행 중인 생성 작업이 없습니다.','hint'));
    for(const j of prepRunning){
      const box=el('div',undefined,'queue-current');box.append(el('strong',j.title+' · 처리 중'),el('small',jobCaption(j)));
      appendStageProgress(box,j.stages,{empty:'작성·준비 처리 중'});
      const cancel=button('준비 취소',()=>{cancelPrepJob(j.id);renderQueue()});
      box.append(cancel);running.append(box);
    }
    for(const j of live.running){
      const box=el('div',undefined,'queue-current');box.append(el('strong',j.title),el('small',jobCaption(j)));
      appendStageProgress(box,j.stages);
      const stopping=cancelling.has(j.id)||retryRows.some(row=>row.id===j.id);
      const cancel=button(stopping?'중지 요청 중…':'진행 중 작업 취소',()=>cancelJob(j,true));
      cancel.disabled=stopping||retryUnavailable;box.append(cancel);running.append(box);
    }
  }
  const list=$('#queue-pending'),merged=[...prepPending,...live.pending];
  const key=JSON.stringify([live.pending,prepPending,retryUnavailable,...cancelling]);
  if(list.dataset.snapshot===key)return;
  list.dataset.snapshot=key;list.replaceChildren();$('#queue-title').textContent='대기 순서 · '+merged.length+'건';
  if(!merged.length){list.append(el('li','대기 중인 작업이 없습니다.','hint'));return}
  merged.forEach((j,i)=>{
    const li=el('li',undefined,'queue-row'),info=el('div');
    const cancel=j.prep
      ?button('취소',()=>{cancelPrepJob(j.id);renderQueue()})
      :button(cancelling.has(j.id)?'취소 중…':'취소',()=>cancelJob(j));
    if(!j.prep){cancel.disabled=cancelling.has(j.id)||retryUnavailable}
    cancel.setAttribute('aria-label',(i+1)+'번째 '+j.title+' 취소');
    info.append(el('strong',j.title+(j.prep?' · 준비':'')),el('small',jobCaption(j)));
    li.append(el('b',String(i+1),'queue-position'),info,cancel);list.append(li);
  });
}
async function refreshRecentResults(){
  const section=$('#queue-recent'),list=$('#queue-recent-list'),status=$('#queue-recent-status'),older=$('#queue-recent-more');
  if(!section||!list||section.dataset.loading||$('#queue-overview')?.hidden)return;
  const limit=Math.max(1,Number(section.dataset.limit)||12);
  const days=section.dataset.days||recentDays();
  section.dataset.days=days;
  section.dataset.loading='1';if(older)older.disabled=true;
  try{
    const page=await api('/mobile/recent-results?'+new URLSearchParams({days,limit:String(limit),offset:'0'}),{cache:'no-store',signal:AbortSignal.timeout(12000)});
    if(!section.isConnected)return;
    const rows=page.jobs||[];
    const snapshot=JSON.stringify([days,rows.map(j=>[j.id,j.status,j.execution_end_time,j.preview_output?.filename,j.execution_error?.exception_message])]);
    if(list.dataset.snapshot!==snapshot){
      list.replaceChildren();list.dataset.snapshot=snapshot;
      for(const job of rows){
        if(job.status==='completed'&&!job.outputs_count&&!job.preview_output&&!(job.archived_outputs||[]).length)continue;
        const row=button('',()=>{
          if(job.status==='failed'){
            openQueueDetail(row,'실패 · '+recentJobTitle(job),(contents)=>fillFailedJob(contents,job),{gallery:true});
            return;
          }
          openQueueDetail(row,recentJobTitle(job),(contents)=>fillCompletedJob(contents,job),{gallery:true});
        });
        row.className='completed-row';
        if(job.status==='failed')row.classList.add('is-failed');
        const when=job.execution_end_time||job.create_time;
        const meta=[when?new Date(when).toLocaleString('ko',{month:'numeric',day:'numeric',hour:'2-digit',minute:'2-digit'}):'',
          job.status==='failed'?'실패':('결과 '+(job.outputs_count||0)+'개'),job.id.slice(0,8)].filter(Boolean).join(' · ');
        const caption=el('span');
        const title=job.title||recentJobTitle(job);
        caption.append(el('strong',title),el('small',meta));
        row.append(jobThumbCover(job),caption);list.append(row);
      }
    }
    const dayLabel=({3:'3일',7:'7일',30:'1달'})[Number(days)]||(days+'일');
    if(status)status.textContent=list.childElementCount?'':'최근 '+dayLabel+' 안에 표시할 실패·완료 결과가 없습니다.';
    if(older)older.hidden=!page.pagination?.has_more;
  }catch{if(status)status.textContent='최근 결과를 불러오지 못했습니다. 다시 연결되면 갱신합니다.'}
  finally{delete section.dataset.loading;if(older)older.disabled=false}
}
function refreshActiveJobProgress(){
  const active=jobs.find(j=>j.k===mode&&['대기 중','생성 중','처리 중'].includes(j.status)&&!j.preview);
  if(!active)return;
  const progress=progressForJob(active.id);
  const box=$('#job-progress');
  if(box){
    box.replaceChildren();
    if(!progress)box.append(el('p',active.status==='생성 중'?'실행 중 · 단계 정보를 불러오는 중…':active.status==='처리 중'?'작성·준비 대기열에 있습니다…':'대기열 위치를 확인하는 중…','hint'));
    else if(progress.phase==='pending')box.append(el('p',(active.prep?'준비 대기 · ':'대기 순서 · ')+(progress.pendingIndex+1)+'번째','hint'));
    else appendStageProgress(box,progress.stages);
  }else if($('#result'))showResult();
  const notice=$('#notice');
  if(!notice||notice.textContent===DISCONNECT_NOTICE)return;
  const soft=/^(접수|대기열|생성 중|처리 중|PC에 작업|H3 실행|실행 중|작성|준비|Gemma|Qwen|모델)/.test(notice.textContent||'');
  if(!soft&&notice.textContent)return;
  if(progress?.phase==='running'){
    const step=(progress.stages||[]).find(s=>s.max>1)||progress.stages?.[0];
    if(active.prep){notice.textContent=step?.name||'처리 중…';return}
    if(!step||!(step.max>0)){notice.textContent='생성 중…';return}
    const value=Math.min(step.max,Math.max(0,step.value));
    const pct=Math.round(100*Math.min(1,value/step.max));
    notice.textContent=step.max>1
      ?('생성 중 · '+step.name+' '+value+' / '+step.max+' 스텝 ('+pct+'%)')
      :('생성 중 · '+step.name+(step.value>0?(' · '+pct+'%'):' 처리 중'));
  }else if(progress?.phase==='pending')
    notice.textContent=(active.prep?'준비 대기열 ':'대기열 ')+(progress.pendingIndex+1)+'번째 · 앞 작업이 끝나면 시작합니다.';
}
function refreshQueue(){
  refreshRecentResults();
  if(!queueRequest)queueRequest=api('/mobile/queue',{cache:'no-store',signal:AbortSignal.timeout(10000)})
    .then(async data=>{
      liveQueue=data;queueOffline=false;
      if(!$('#queue-running'))return;
      try{retryRows=await retrySnapshot(data);retryUnavailable=false}catch{retryRows=[];retryUnavailable=true}
    }).catch(()=>{queueOffline=true})
    .finally(()=>{queueRequest=null;renderQueue();refreshActiveJobProgress()});
  return queueRequest;
}
let healthProbe=null;
function releaseStuckUi(reason){
  if(locked.size){locked.clear();draw()}
  let changed=false;
  for(const j of jobs){
    if(['대기 중','생성 중','처리 중'].includes(j.status)){
      j.status='실패';j.error=reason;j.prep=null;changed=true;
      if(mode===j.k)showResult();
    }
  }
  prepQueue.length=0;prepActive=null;
  if(changed)save();
}
async function reconcileStoredJobs(){
  // localStorage keeps failed CUDA OOM rows after refresh even when PC history no longer has them.
  let changed=false;
  for(const j of jobs){
    if(!['실패','대기 중','생성 중','기록 없음'].includes(j.status))continue;
    if(String(j.id).startsWith('prep-')||j.prep)continue;
    let response;
    try{response=await fetch('/api/jobs/'+encodeURIComponent(j.id),{cache:'no-store',signal:AbortSignal.timeout(8000)})}
    catch{continue}
    if(response.status===404){
      if(j.status!=='기록 없음'||j.error){j.status='기록 없음';j.error='';changed=true}
      continue;
    }
    if(!response.ok)continue;
    const h=await response.json();
    if(h.status==='completed'){
      j.status='완료';j.error='';j.items=jobMedia(h.outputs,j.k);j.settings=jobSettings(h);
      if(j.k==='image'&&Array.isArray(h.outputs?.['65']?.text))j.english=h.outputs['65'].text.join('\n');
      changed=true;
    }else if(h.status==='cancelled'){
      if(j.status!=='취소됨'||j.error){j.status='취소됨';j.error='';changed=true}
    }else if(h.status==='pending'||h.status==='in_progress'){
      const next=h.status==='in_progress'?'생성 중':'대기 중';
      if(j.status!==next||j.error){j.status=next;j.error='';changed=true}
    }else if(h.status==='failed'){
      const msg=h.execution_error?.exception_message||'';
      if(isMemoryFailure(msg)&&Date.now()-j.when>120000){
        // Keep the row for history, but drop sticky OOM text from the live result surface.
        if(j.error){j.error='';changed=true}
      }else if(msg&&j.error!==msg){j.error=msg;j.status='실패';changed=true}
    }
  }
  for(const j of jobs){
    if(j.status==='기록 없음'&&j.error){j.error='';changed=true}
  }
  if(changed){save();if($('#result'))showResult()}
}
async function probeHealth(){
  try{
    await api('/mobile/health',{cache:'no-store',signal:AbortSignal.timeout(5000)});
    if(queueOffline){queueOffline=false;refreshQueue()}
    if($('#notice')?.textContent===DISCONNECT_NOTICE)message('');
    await reconcileStoredJobs();
  }catch{
    queueOffline=true;renderQueue();
    releaseStuckUi('PC 연결이 끊겼거나 ComfyUI가 종료됐습니다. 다시 시작한 뒤 재시도하세요.');
    message(DISCONNECT_NOTICE);
  }
}
function startHealthProbe(){
  if(healthProbe)return;
  void probeHealth();
  healthProbe=setInterval(()=>void probeHealth(),15000);
  document.addEventListener('visibilitychange',()=>{if(!document.hidden)void probeHealth()});
}
startHealthProbe();
let polling=false;
async function poll(){
  if(polling)return;polling=true;try{
    for(const j of jobs.filter(j=>!['완료','실패','기록 없음','취소됨'].includes(j.status))){
      if(String(j.id).startsWith('prep-')||j.prep)continue;
      let response;
      try{response=await fetch('/api/jobs/'+encodeURIComponent(j.id),{signal:AbortSignal.timeout(10000)})}
      catch{
        if(Date.now()-j.when>45000){
          j.status='실패';j.error='PC 응답이 없습니다. ComfyUI가 종료됐거나 과부하일 수 있습니다.';save();
          if(mode===j.k)showResult();
        }
        continue;
      }
      if(j.status==='취소됨')continue;
      if(response.status===404){if(Date.now()-j.when>20000){j.status='기록 없음';j.error='';save();if(mode===j.k)showResult()}continue}
      if(!response.ok)continue;
      const h=await response.json();if(j.status==='취소됨')continue;let status;
      if(h.status==='pending'||h.status==='in_progress')status=h.status==='in_progress'?'생성 중':'대기 중';
      else if(h.status==='completed'){
        status='완료';j.error='';j.items=jobMedia(h.outputs,j.k);
        if(j.k==='extend')refreshSheetLibrary();
        j.settings=jobSettings(h);
        if(j.k==='image'&&Array.isArray(h.outputs?.['65']?.text))j.english=h.outputs['65'].text.join('\n');
      }else if(h.status==='cancelled'){status='취소됨';j.error=''}else{status='실패';j.error=h.execution_error?.exception_message||'PC에서 작업이 중단됐습니다.'}
      if(j.status!==status){j.status=status;save();if(mode===j.k)showResult()}
    }
  }catch{/* Jobs stay available for retry when the phone reconnects. */}finally{
    polling=false;
  }
}
$('#jobs').onclick=openJobs;
for(const [k,v] of Object.entries(modes)){
  if(k==='image_h3')continue;
  const b=button('',()=>openMode(k));b.dataset.mode=k;const icon=el('b',v[4]);icon.setAttribute('aria-hidden','true');b.append(icon,el('span',v[0]));$('nav div').append(b);
}
function updateJobs(){if(!document.hidden){poll();refreshQueue();refreshWriterStatus()}}
let jobsTimer=null;
function scheduleJobsTimer(){
  if(jobsTimer)clearInterval(jobsTimer);
  const active=liveQueueBusy()||prepQueue.length||prepActive||jobs.some(j=>['대기 중','생성 중','처리 중'].includes(j.status));
  jobsTimer=setInterval(updateJobs,active?1000:4000);
}
desktopLayout.addEventListener('change',fitWorkspace);
fitWorkspace();openMode(mode);updateJobs();scheduleJobsTimer();setInterval(scheduleJobsTimer,2000);document.addEventListener('visibilitychange',()=>{updateJobs();scheduleJobsTimer()});
setInterval(syncLatestWriter,5000);document.addEventListener('visibilitychange',syncLatestWriter);
function keyboard(){document.body.classList.toggle('typing',Boolean(window.visualViewport&&innerHeight-visualViewport.height>150&&document.activeElement?.matches('textarea,input')))}
window.visualViewport?.addEventListener('resize',keyboard);document.addEventListener('focusout',()=>requestAnimationFrame(keyboard));
