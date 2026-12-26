<script setup>
import {ref, computed} from 'vue'
import StudyFigure from '../StudyFigure.vue'
const mode=ref(0), n=ref(1)
const empty=computed(()=>mode.value===3)
const cells=computed(()=>[0,8,9].map((x,i)=>mode.value===i?n.value:x))
const safe=computed(()=>mode.value===1||mode.value===2)
const output=computed(()=>empty.value?'put 越界':cells.value[0]===3?'data 越界':String(10*(cells.value[0]+1)))
</script>
<template>
<StudyFigure label="旧索引 k = 0。写入后应该读哪一行？">
  <div class="controls">dst
    <button v-for="(s,i) in ['同起点','覆盖第二格','分离','空']" :key="s" :aria-pressed="mode===i" @click="mode=i">{{s}}</button>
  </div>
  <div class="controls">写入 n
    <button v-for="v in [0,1,3]" :key="v" :aria-pressed="n===v" @click="n=v">{{v}}</button>
  </div>
  <div aria-live="polite">
    <div class="array">
      <div v-for="(v,i) in cells" :key="i" class="sheet" :class="{active:i===mode}">
        <div>{{i===0?'idx[0]':i===1?'idx[1]':'其余'}}</div>
        <b>{{[0,8,9][i]}} {{i===mode?'→ '+v:''}}</b>
        <small>{{i===mode?'dst[0]':'　'}}</small>
      </div>
    </div>
    <div class="readout">
      <span>原程序<br><b>{{output}}</b></span>
      <span>盲目复用<br><b>{{empty?'put 越界':'10'}}</b></span>
      <span>带守卫<br><b class="value">{{safe?'10':output}}</b></span>
    </div>
    <div class="hint">{{empty?'先在 put 失败，后续没有读取。':safe?'首元素分离。改写只复用索引，不省略 data 检查。':n===3?'实际索引已越界，旧索引仍在界内。':n===1?'两个索引都合法，却选中了不同行。':'写回相同值。只检查访问位置的守卫仍会拒绝复用。'}}</div>
  </div>
</StudyFigure>
</template>
<style scoped>
.array,.readout{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;text-align:center}
.array .sheet{padding:7px 1px}
.array b,.array small{display:block}
.array b{font-size:18px}
.readout{margin-top:13px}
</style>
