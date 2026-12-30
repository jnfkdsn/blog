<script setup>
import "./collectives.css"
import { ref, computed } from "vue"
const close = ref(false)
const single = ref(false)
const gpu = computed(() => close.value ? 1 : 2)
const nic = computed(() => single.value ? 0 : 1)
const ports = computed(() => single.value ? [2,0] : [1,1])
const branches = computed(() => close.value ? [2,0] : [1,1])
const lower = computed(() => Math.max(...ports.value)*40)
const bound = computed(() => Math.max(lower.value, Math.max(...branches.value)*31.25))
const points = [37,111,189,263]
const switches = [74,226]
const sideGpu = side => [0, side ? 2 : gpu.value]
const edge = (count,rate) => ({on:count>0, hot:count*1000/rate===bound.value})
</script>
<template>
  <figure class="di" data-demo="FabricMap">
<div class="choose" role="group" aria-label="左机秩 1 使用的 GPU">
      <b>秩 1</b>
      <button :aria-pressed="!close" @click="close=false">G2 · 分开</button>
      <button :aria-pressed="close" @click="close=true">G1 · 共用 A</button>
    </div>
    <div class="choose" role="group" aria-label="秩 1 的网络出口">
      <b>出口</b>
      <button :aria-pressed="!single" @click="single=false">各走一口</button>
      <button :aria-pressed="single" @click="single=true">都走 N0</button>
    </div>
    <svg viewBox="0 0 300 442" role="img" :aria-label="'从上向下，左机 G0 和 G'+gpu+' 通过 N0 和 N'+nic+' 送往右机 G0 和 G2'">
      <g v-for="(x,i) in switches" :key="'wire'+i">
        <path :d="'M'+x+' 188V254'" :class="edge(ports[i],25)"/>
        <text :x="x+(i?-36:36)" y="221" :class="edge(ports[i],25)">{{ports[i]}} MB</text>
      </g>
      <g v-for="side in [0,1]" :key="side">
        <g v-for="(x,j) in points" :key="j">
          <path :d="'M'+x+' '+(side?410:32)+'L'+switches[Math.floor(j/2)]+' '+(side?378:64)" :class="{on:sideGpu(side).includes(j)}"/>
          <rect :x="x-30" :y="side?411:3" width="60" height="28" rx="6" :class="{on:sideGpu(side).includes(j)}"/>
          <text :x="x" :y="side?426:18">G{{j}}</text>
        </g>
        <g v-for="(x,i) in switches" :key="i">
          <path :d="'M'+x+' '+(side?376:66)+'V'+(side?308:134)" :class="edge(side?1:branches[i],32)"/>
          <text :x="x+(i?-36:36)" :y="side?345:97" :class="edge(side?1:branches[i],32)">{{side?1:branches[i]}} MB</text>
          <rect :x="x-25" :y="side?366:49" width="50" height="27" rx="6"/>
          <text :x="x" :y="side?381:64">{{i?'B':'A'}}</text>
          <path :d="'M'+x+' '+(side?310:132)+'V'+(side?254:188)" :class="edge(ports[i],32)"/>
          <rect :x="x-27" :y="side?246:169" width="54" height="27" rx="6" :class="{on:ports[i]}"/>
          <text :x="x" :y="side?261:184">N{{i}}</text>
        </g>
        <rect x="28" :y="side?294:119" width="244" height="29" rx="7"/>
        <text x="150" :y="side?310:135">{{side?'右机':'左机'}} · 交换机 S</text>
      </g>
    </svg>
    <div class="readout" aria-live="polite">
      <div>秩 0　G0 → A → S → N0</div>
      <div>秩 1　G{{gpu}} → {{close?'A':'B'}} → S → N{{nic}}</div>
      <div>网络下界 {{lower}} μs，左机上行下界 {{close?62.5:31.25}} μs。合并约束后至少 <b class="bound">{{bound}} μs</b>。</div>
    </div>
    <figcaption>数据从上向下流动。细灰线空闲，最粗的线决定当前下界。标数表示两条消息合计在该方向传输的十进制 MB。右机固定把两份数据分别交给 G0、G2。</figcaption>
  </figure>
</template>
<style scoped>
.bound{white-space:nowrap}

svg{width:100%;max-width:394px;display:block;margin:6px auto}
path,rect{stroke:var(--line);stroke-width:1.5;fill:var(--vp-c-bg)}
path{fill:none}
.on{stroke:var(--accent)}
path.on{stroke-width:3}
path.hot{stroke:var(--warm);stroke-width:6}
text{fill:var(--vp-c-text-1);text-anchor:middle;dominant-baseline:middle;font-size:15px;stroke:none!important}
text.hot{fill:var(--warm);font-weight:700}

</style>
