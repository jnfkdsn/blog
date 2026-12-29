<script setup>
import {ref} from 'vue'
const enabled=ref(true), effect=ref(false), values=[-6, 0, 1, 120, -4, 99, 10]
</script>

<template>
  <section class="bench device-plot domain study" aria-label="结果无人使用时，开关、写入与死代码删除">
    <b>调用者总是返回 X</b>
    <div class="bar">
      <label><input type="checkbox" v-model="enabled">这次开启限幅</label>
      <label><input type="checkbox" v-model="effect">真分支写标志</label>
    </div>
    <small>本次执行，标志初值为 0。切换开关只改变运行时输入。</small>
    <div class="cells" style="--n:7"><span v-for="(x,i) in values" :key="i" :class="{on:enabled&&(x<-4||x>99)}">{{enabled?Math.max(-4,Math.min(99,x)):x}}</span></div>
    <small>上面是未优化时的 Y，下面是实际交出的 X。</small>
    <div class="cells" style="--n:7"><span v-for="(x,i) in values" :key="i">{{x}}</span></div>
    <div class="duo">
     <div class="choice">原程序的标志 <b>{{effect&&enabled?99:0}}</b></div>
     <div class="choice">删除后的标志 <b>0</b></div>
    </div>
    <div class="result" aria-live="polite">
      <b>编译时{{effect?'保留':'删除'}} scf.if。</b>
      {{effect?(enabled?'本次可从标志读出差别。':'本次标志相同。但开关可能为真，整段删除对其他调用不成立。'):'开关的两种取值都不会留下可见效果，结果也无人使用。'}}
    </div>
  </section>
</template>

<style scoped>
@import './study.css';

</style>
