<script setup>
import './compile.css'
import { ref, computed } from 'vue'

const mode = ref(1)
const decode = ref(false)
const warm = computed(() => mode.value === 1)
const sizes = [1, 2, 4, 8, 16, 32, 64, 128, 192]
const runs = ['首次构建', '重启装载', '只开融合', '显式头数']
</script>

<template>
<figure class="ve vc" data-demo="Programs">
  <div class="controls" role="group" aria-label="启动条件">
    <button v-for="(label,i) in runs" :key="i" :aria-pressed="mode===i" @click="mode=i">{{label}}</button>
  </div>
  <div class="pipe" aria-live="polite">
    <strong>{{ warm ? '从 1 份 AOT 入口恢复调用关系' : '1 张主干图切成 57 段' }}</strong>
    <div class="blocks" aria-hidden="true">
      <i v-for="n in 57" :key="n" :class="{boundary:n%2===0}"></i>
    </div>
    <div><b class="focus">29 个普通区间</b> 与 <b class="extra">28 个注意力区间</b> 交替出现</div>
    <div class="lineage" aria-label="普通区间对三份子产物的引用次数">
      <span>首段<b>1 次引用</b></span>
      <span>中间段<b>27 次引用</b></span>
      <span>末段<b>1 次引用</b></span>
    </div>
    <div v-if="warm">装载 3 份子产物，本次编译入口调用 0 次。</div>
    <div v-else>编译入口调用 29 次，保存 3 份子产物和 1 份 AOT 入口。</div>
    <div v-if="mode>=2">同一融合 Pass 三次调用分别匹配 {{ mode===2 ? '0、0、0' : '1、1、0' }} 次。</div>
  </div>

  <div class="subtitle"><strong>本进程捕获 264 张设备图</strong><span class="dim">每个方格是一张图</span></div>
  <div class="controls" role="group" aria-label="服务批次">
    <button :aria-pressed="!decode" @click="decode=false">33 行提示</button>
    <button :aria-pressed="decode" @click="decode=true">单行解码</button>
  </div>
  <div class="matrix">
    <div class="dim">分段 · 9 个行数规格 × 29 个普通区间</div>
    <div v-for="n in sizes" :key="n" class="row" :class="{use:!decode && n===64}">
      <span>{{n}}</span>
      <div class="cells" aria-hidden="true"><i v-for="j in 29" :key="j"></i></div>
    </div>
    <div class="whole">
      <span class="dim">整段 · 3 种请求数</span>
      <b v-for="n in [1,2,4]" :key="n" :class="{use:decode && n===1}">{{n}}</b>
    </div>
  </div>
  <div class="lane safe bottom" aria-live="polite">
    <strong>{{decode ? 'FULL · 1 张图重放 1 次' : 'PIECEWISE · 64 行，重放 29 次'}}</strong>
    <div>{{decode ? '一次重放已包含主干内的注意力。' : '33 行补到 64 行。父图在分段重放之间调用注意力。'}}</div>
    <div v-if="mode>=2">另采设备时间线，本批融合内核调用 {{ mode===2 ? '0' : '28' }} 次。</div>
  </div>
  <figcaption>切换启动条件，观察编译与装载的区别。再换一批输入，绿色标出这次实际使用的图。只开融合与显式头数各自独立构建，内核次数来自装载各自产物后的跟踪。</figcaption>
</figure>
</template>

<style scoped>
.pipe,.matrix {padding:10px 12px;background:var(--panel);border-radius:10px;}
.blocks,.cells {display:grid;grid-template-columns:repeat(57,minmax(0,1fr));gap:2px;}
.blocks {margin:10px 0 5px;}
.blocks i {height:17px;background:var(--blue);border-radius:1px;}
.blocks .boundary {background:var(--warm);}
.lineage {display:grid;grid-template-columns:1fr 1.5fr 1fr;gap:6px;margin:10px 0;}
.lineage span {padding:5px 0;text-align:center;color:var(--ink);background:var(--paper);border-top:2px solid var(--blue);}
.lineage b {display:block;color:var(--blue);}
.row {display:grid;grid-template-columns:28px 1fr;align-items:center;gap:8px;font-size:12px;text-align:right;color:var(--muted);line-height:1.4;}
.cells {grid-template-columns:repeat(29,minmax(0,1fr));}
.cells i {background:var(--muted);opacity:.27;height:10px;border-radius:1px;}
.use {color:var(--teal);font-weight:700;}
.use i {opacity:1;background:var(--teal);}
.whole {display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-top:9px;border-top:1px solid var(--edge);padding-top:8px;}
.whole b {width:2em;text-align:center;background:var(--paper);border:1px solid var(--edge);border-radius:5px;}
.whole b.use {color:var(--paper);background:var(--teal);}
@media(max-width:450px){.blocks,.cells{gap:1px;}.lineage{font-size:12px;}.pipe,.matrix{padding:8px;}.whole b{width:1.65em;}}
</style>
