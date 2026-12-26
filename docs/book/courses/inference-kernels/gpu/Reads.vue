<script setup>
import {computed,ref} from 'vue'
import src from '../../../../../examples/inference-kernels/results/ncu.json'
import './panels.css'
const scope=ref('range'), arrays=ref(4)
const data=computed(()=>src.working_set.filter(s=>s.scope===scope.value&&s.arrays===arrays.value).map(s=>{
 const hit=s.counters['lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum']
 const miss=s.counters['lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum']
 return {hit,miss,ratio:100*miss/(miss+hit),n:s.launches,run:s.run}
}))
</script>
<template>
 <figure class="ker cache">
  <div class="panel">
   <div class="top">L2 读扇区命中与未命中<span class="label">每次 4096 行</span></div>
   <div class="options">
    <button v-for="n in [1,4,8,16,32]" :key="n" :aria-pressed="n===arrays" @click="arrays=n">{{n*4}} MiB</button>
   </div>
   <div class="options">
    <button :aria-pressed="scope==='single'" @click="scope='single'">第 65 次</button>
    <button :aria-pressed="scope==='range'" @click="scope='range'">连续 160 次</button>
   </div>
   <div class="legend"><span>命中</span><span>未命中</span></div>
   <div aria-live="polite">
    <section v-for="r in data" :key="r.run">
     <div class="line"><strong>采集 {{r.run}}</strong><b>未命中 {{r.ratio.toFixed(2)}}%</b></div>
     <div class="strip"><i :style="{width:(100-r.ratio)+'%'}"/></div>
     <div class="line label"><span>命中 {{r.hit}}</span><span>未命中 {{r.miss}}</span></div>
     <div>每次启动平均未命中 <b class="num">{{(r.miss/r.n).toFixed(1)}}</b> 个扇区</div>
    </section>
   </div>
   <div class="answer">轮换 {{arrays}} 份 4 MiB 输入。{{scope==='range'?'先运行 64 次。两条横条各来自一个完整区间。':'先运行 64 次，只采集随后的一次启动。'}}</div>
  </div>
  <figcaption>每条横条的全长代表这次采集的全部指定来源的 L2 读扇区。相同的比例不意味着相同的总量。不同设置分别起进程，两种采集没有逐次配对。</figcaption>
 </figure>
</template>
<style scoped>
.cache .legend{display:flex;gap:1em;margin:14px 0;font-size:13px}
.cache .legend span:before{content:'';display:inline-block;width:12px;height:9px;background:var(--ac);margin-right:6px}
.cache .strip,.cache .legend span+span:before{background:var(--amber)}
.cache .strip{overflow:hidden}
.cache .strip i{border-radius:0}
.cache section{border-top:1px solid var(--edge);padding:4px 0 10px}
</style>
