<script setup>
import { computed, ref } from 'vue'
import '../performance/panels.css'
const block = ref(4)
const grouped = ref(false)
const rounds = computed(()=>12/block.value)
const step = computed(()=>2+(grouped.value ? 4*Math.ceil((block.value+2)/4) : block.value+2))
</script>
<template>
  <figure class="perf">
    <div class="sheet">
      <div class="opts">
        <button v-for="(s,j) in ['每行一单位','每四行一组']" :key="s" :aria-pressed="grouped===!!j" @click="grouped=!!j">{{s}}</button>
      </div>
      <div class="opts">块长
        <button v-for="c in [1,2,3,4,6,12]" :key="c" :aria-pressed="block===c" @click="block=c">{{c}}</button>
      </div>
      <div class="line">每轮 {{2+block}} 行，共 {{rounds}} 轮 <strong>轮时 {{step}}</strong></div>
      <small>两条短请求同步交付，圆点标出每次交付</small>
      <div class="axis"><i v-for="i in rounds" :key="i" :style="{width: step/72*100+'%'}" /></div>
      <small>长请求每轮推进一块，末端方块标出首次交付</small>
      <div class="axis all"><i :style="{width: step*rounds/72*100+'%'}"/></div>
      <div class="line scale"><span v-for="t in [0,18,36,54,72]" :key="t">{{t}}</span></div>
      <div aria-live="polite"><output>短请求间隔 {{step}}，长请求首次等待 {{step*rounds}}</output></div>
    </div>
    <figcaption>固定时间轴，单位为假想轮时模型中的一单位。两种机器每轮都有两单位启动开销，只画到长提示处理完毕。</figcaption>
  </figure>
</template>
<style scoped>
.axis{display:flex;background:var(--vp-c-divider);height:3px;margin:16px 5px;color:var(--vp-c-brand-1)}
.axis i{background:currentColor;position:relative}
.axis i::after{content:"";position:absolute;right:-4px;top:-3px;background:currentColor;border-radius:50%;width:9px;height:9px}
.all{color:var(--vp-c-warning-1)}
.all i::after{border-radius:1px}
.scale{font-size:12px;color:var(--vp-c-text-2)}
</style>
