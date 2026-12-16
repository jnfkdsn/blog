<script setup>
import { computed,ref } from 'vue'
import '../performance/panels.css'
import log from '../../../../../examples/inference-systems/results/prefix.txt?raw'
const records=JSON.parse(log.trim().split('\n')[2]).records
const order=ref(0)
const overwrite=ref(true)
const cities={B:'北京',G:'广州'}
const row=computed(()=>records[order.value])
</script>

<template>
  <figure class="perf">
    <div class="sheet">
      <div class="opts">
        <button v-for="(r,i) in records" :key="i" :aria-pressed="i===order" @click="order=i">{{ r.order[0] }} 先写，{{ r.order[1] }} 后写</button>
      </div>
      <div class="opts">
        <button v-for="v in [false,true]" :key="String(v)" :aria-pressed="overwrite===v" @click="overwrite=v">{{ v?'注入覆盖':'正确副本' }}</button>
      </div>
      <div class="line">写完城市名时的页表，覆盖位置 0–31</div>
      <div v-for="k of ['B','G']" :key="k" class="branch" :class="{bad:overwrite && row.order[0]===k}">
        <b>{{ k }} · {{ cities[k] }}　页表 [{{ row.pages[k].join(', ') }}]</b>
        <div>位置 31 读到“{{ cities[overwrite ? row.order[1] : k] }}”的键和值</div>
        <div class="line"><span>最高分编号 {{ overwrite?row.results[k].bad_top:row.results[k].after_next }}</span>
          <output>总变差 {{ (overwrite?row.results[k].bad_tv:0).toFixed(4) }}</output>
        </div>
      </div>
    </div>
    <figcaption>两条分支再向位置 32 输入“的”，各自与独立运行的下一步预测比较。新分配的第三页未画出。切换顺序，观察哪一条分支的分布发生变化。</figcaption>
  </figure>
</template>
<style scoped>
.branch{border-left:4px solid #188474;background:var(--vp-c-bg);padding:10px 12px;margin-top:8px;border-radius:4px}
.branch.bad{border-color:#ce7123}
.branch .line{margin-bottom:0}
</style>
