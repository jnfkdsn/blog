<script setup>
import {computed,ref} from 'vue'
const past=ref(2), size=ref(2), mode=ref('偏移因果')
const last=i=>mode.value==='全开放'?past.value+size.value-1:mode.value==='左上对齐'?i:past.value+i
const count=computed(()=>Array.from({length:size.value},(_,i)=>Math.abs(last(i)-past.value-i)).reduce((a,b)=>a+b))
const cell=(i,j)=>j<=last(i)?(j<=past.value+i?'可见':'泄漏'):(j<=past.value+i?'漏读':'遮住')
</script>
<template>
  <figure class="lm-fig kv-mask">
    <div class="choices">历史 P
      <button v-for="p in [0,1,2,3]" :key="p" type="button" :aria-pressed="p===past" @click="past=p">{{p}}</button>
    </div>
    <div class="choices">新增 S
      <button v-for="s in [1,2,3]" :key="s" type="button" :aria-pressed="s===size" @click="size=s">{{s}}</button>
    </div>
    <div class="choices">
      <button v-for="m in ['偏移因果','左上对齐','全开放']" :key="m" type="button" :aria-pressed="mode===m" @click="mode=m">{{m}}</button>
    </div>
    <div class="matrix" :style="{'--n':size+past}">
      <span>键 →</span>
      <span v-for="j in size+past" :key="j" :class="{new:j>past}">{{j>past?'新':'旧'}}{{j-1}}</span>
      <template v-for="i in size" :key="'r'+i">
        <span>查 {{past+i-1}}</span>
        <span v-for="j in size+past" :key="j" :data-cell="cell(i-1,j-1)" :class="{self:j===past+i}">{{cell(i-1,j-1)}}</span>
      </template>
    </div>
    <div class="answer" aria-live="polite">{{count ? (mode==='全开放'?'读到未来的格数':'缺失的格数')+'为 '+count : '每一行都恰好读到自己为止'}}</div>
    <figcaption>横轴按完整序列编号，纵轴只画新查询。细框里是查询自身的键。先让 P 或 S 改变，再看哪种错误会暂时消失。</figcaption>
  </figure>
</template>
<style src="../transformer/figures.css"></style>
<style scoped>
.matrix{display:grid;grid-template-columns:2.8em repeat(var(--n), minmax(0,1fr));gap:3px;text-align:center;line-height:2.6;font-size:14px}
.matrix span{border-radius:4px;white-space:nowrap}
.new{color:var(--blue)}
[data-cell="可见"]{background:var(--faint);color:var(--teal)}
[data-cell="遮住"]{color:var(--quiet);background:var(--panel)}
[data-cell="漏读"],[data-cell="泄漏"]{color:var(--amber);background:color-mix(in srgb,var(--amber) 13%,transparent);font-weight:650}
.self{outline:1px solid currentColor;outline-offset:-1px}
@media(max-width:440px){.matrix{font-size:12px;gap:2px}}
</style>
