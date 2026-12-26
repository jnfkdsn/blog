<script setup>
import { computed, nextTick, ref } from 'vue'
import data from '../../../../../examples/inference-kernels/results/survey.json'
import './panels.css'

const scopes = {all:'整份报告',python:'python',cpp:'cpp',outside:'标记外'}
const place = a => Object.keys(data.markers).find(k=>{
  const [start,end] = data.markers[k]
  return a.start >= start && a.start+a.ns <= end
}) || 'outside'
const gpu = new Map(data.gpu.map(k=>[k.id,k]))
const rows = data.api.map(a=>({...a,scope:place(a),device:gpu.get(a.id)}))
const scope = ref('all')
const sort = ref('start')
const selected = ref(rows[0])
const list = ref(null)
const view = computed(()=>rows.filter(a=>scope.value==='all'||a.scope===scope.value)
  .sort((a,b)=>sort.value==='start'?a.start-b.start:b.ns-a.ns))
async function show(range,order) {
  const keep = range===scope.value && order==='start' && sort.value==='ns'
  scope.value=range
  sort.value=order
  if (!keep) selected.value=view.value[0]
  await nextTick()
  const box=list.value
  const row=box.querySelector('.entry[aria-pressed="true"]')
  box.scrollTop=keep ? row.offsetTop-(box.clientHeight-row.offsetHeight)/2 : 0
}
const calls = computed(()=>view.value.filter(a=>a.device?.grid))
const total = items=>items.reduce((s,a)=>s+a.ns,0)
const us = n=>(n/1000).toFixed(3)
const sync = computed(()=>view.value.filter(a=>a.name==='cudaStreamSynchronize'))
const onDevice = computed(()=>selected.value.device)
const endpoint = computed(()=>data.markers[scope.value])
</script>
<template>
<figure class="ker survey">
 <div class="panel">
  <div class="top">Nsight Systems · CUDA 调用与设备活动<span class="label">单位 μs</span></div>
  <div class="options" aria-label="按主机区间选择记录">
   <button v-for="(name,key) in scopes" :key="key" :aria-pressed="scope===key" @click="show(key,sort)">{{name}}</button>
  </div>
  <div v-if="endpoint">主机标记 {{us(endpoint[0])}} – {{us(endpoint[1])}}，跨度 {{us(endpoint[1]-endpoint[0])}}</div>
  <div class="metrics">
    <span>API 调用<b>{{view.length}}</b></span>
    <span>启动内核<b>{{calls.length}}</b></span>
    <span>异步拷贝<b>{{view.filter(a=>a.device?.bytes).length}}</b></span>
    <span>流同步<b>{{sync.length}}</b></span>
  </div>
  <div>流同步占 API 总用时 {{us(total(sync))}} / {{us(total(view))}} = <b>{{(total(sync)*100/total(view)).toFixed(1)}}%</b></div>
  <div class="options">
    <button :aria-pressed="sort==='start'" @click="show(scope,'start')">按开始时间</button>
    <button :aria-pressed="sort==='ns'" @click="show(scope,'ns')">按耗时降序</button>
  </div>
  <div ref="list" class="records">
    <div class="record header"><span>编号</span><span>主机 API · 所在区间</span><span>开始</span><span>耗时</span></div>
    <button v-for="a in view" :key="a.id" class="record entry" :aria-pressed="selected.id===a.id" @click="selected=a">
      <b>{{a.id}}</b><span>{{a.name}} <small>{{scopes[a.scope]}}</small></span><span>{{us(a.start)}}</span><span>{{us(a.ns)}}</span>
    </button>
  </div>
  <div class="answer" aria-live="polite">
    <b>关联号 {{selected.id}}</b> · {{selected.name}}<br/>
    <template v-if="onDevice">
      流 {{onDevice.stream}} · {{onDevice.name}} {{onDevice.op}}
      <template v-if="onDevice.grid"><br/>网格 {{onDevice.grid.join(' × ')}}，块 {{onDevice.block.join(' × ')}}</template>
      <template v-else> · {{onDevice.bytes}} 字节</template>
      <br/>设备开始 {{us(onDevice.start)}}，耗时 {{us(onDevice.ns)}} μs
    </template>
    <template v-else>没有与此编号配对的内核或拷贝。主机调用在 {{us(selected.start+selected.ns)}} μs 返回。</template>
  </div>
 </div>
 <figcaption>点选一行查看设备活动。从耗时排序切回开始时间时保留选中项，方便查找前后的调用。所有时间减去了同一个起点，区间归属只看发起调用的主机线程。</figcaption>
</figure>
</template>
<style scoped>
.records{position:relative;max-height:280px;overflow-y:auto;border:1px solid var(--edge);border-radius:7px;font-size:13px;scroll-padding:48px 0 4px}
.record{display:grid;width:100%;grid-template-columns:38px minmax(0,1fr) 70px 62px;gap:4px;text-align:left;align-items:center;padding:6px 8px;border-bottom:1px solid var(--edge);line-height:1.4;color:var(--text)}
.record span:nth-last-child(-n+2){text-align:right}
.header{position:sticky;top:0;background:var(--vp-c-bg-soft);color:var(--hint);z-index:1}
.record small{color:var(--hint);font-size:12px}
.entry:hover{background:var(--vp-c-bg-soft)}
.entry[aria-pressed=true]{background:var(--tile);color:var(--ac)}
.entry:focus-visible{outline-offset:-2px}
@media(max-width:560px){
 .record{grid-template-columns:34px 1fr 1fr;gap:2px;font-size:12px}
 .record span:nth-child(2){grid-area:2/1/3/4}
 .header span:nth-child(2){display:none}
}
</style>
