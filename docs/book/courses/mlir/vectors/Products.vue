<script setup>
import {computed,ref} from 'vue'
const a=[1,2,3,4,2,1,4,3], b=[3,1,2,2,4,1,1,2,3,4,2,1]
const dot=ref(true),step=ref(1)
const focus=computed(()=>dot.value&&step.value ? step.value-1 : 5)
const term=(p,t)=>a[Math.floor(p/3)*4+t]*b[3*t+p%3]
function used(p,t){return (dot.value?p:t)<step.value}
const s=computed(()=>Array.from({length:6},(_,p)=>5+[0,1,2,3].reduce((n,t)=>n+(used(p,t)?term(p,t):0),0)))
function change(mode){dot.value=mode; step.value=1}
function bright(k,p){
  const m=step.value-1
  if(m<0)return false
  if(k===0)return dot.value?Math.floor(p/4)===Math.floor(m/3):p%4===m
  if(k===1)return dot.value?p%3===m%3:Math.floor(p/3)===m
  return !dot.value||m===p
}

</script>

<template>
  <section class="bench" aria-label="点积逐个完成输出，外积逐层更新">
    <div class="bar"><button :aria-pressed="dot" @click="change(true)">点积</button><button :aria-pressed="!dot" @click="change(false)">外积</button>
      <label>已做 {{step}} / {{dot?6:4}} 步 <input type="range" min="0" :max="dot?6:4" v-model.number="step"></label>
    </div>
    <div class="arrays">
      <div v-for="(table,k) of [a,b,s]" :key="k">
        {{['A','B','部分和'][k]}}
        <div class="matrix" :style="{'--n': k===0?4:3}">
          <span v-for="(v,p) of table" :key="p" :class="{hit:bright(k,p),selected:k===2 && p===focus}">{{v}}</span>
        </div>
      </div>
    </div>
    <div class="result" aria-live="polite">
      <div>{{!step?'初值全为 5':dot?'刚算完第 '+step+' 个输出，用了四项乘积。':'刚用 t = '+(step-1)+' 更新六个输出，各加一项。'}}</div>
      <div v-if="step">({{Math.floor(focus/3)}}, {{focus%3}}) 处为 5 <template v-for="t of [0,1,2,3]" :key="t"><span v-if="used(focus,t)">+ {{a[4*Math.floor(focus/3)+t]}}×{{b[3*t+focus%3]}} </span></template>= {{s[focus]}}</div>
    </div>
    <small>亮色标出刚用到的输入和更新的部分和，粗框对应上面的算式。将两种顺序分别推到最后，比较同一位置的结果。</small>
  </section>
</template>

<style scoped>
@import './axes.css';
</style>
