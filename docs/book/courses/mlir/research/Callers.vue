<script setup>
import {ref} from 'vue'
const k=ref(1), fresh=ref(true)
const cases=['独立上限','共享上限','另一位实参']
const desc=['只有 local 的上界放宽到 100。','shared 的结果流向九处。capped 在比较前又做了一次限幅。','other 通过 id 的入口合流，影响了仍然传入 20 的 small。']
const names=['local',...Array.from({length:8},(_,i)=>'use'+i),'capped','small','other']
const group=n=>n===0?0:n<10?1:2
const changed=n=>fresh.value&&group(n)===k.value&&n!==9
</script>

<template>
  <section class="bench device-plot domain study" aria-label="编辑一处后，沿共享函数追踪失效">
    <div class="bar"><button v-for="(v,i) in cases" :key="v" :aria-pressed="k===i" @click="k=i">{{v}}</button></div>
    <div class="bar"><label><input type="checkbox" v-model="fresh">应用编辑并从头求解</label></div>
    <div class="choice" v-if="k===2">small 传 20 → id ← other 传 {{fresh?120:20}}<br>id 入口状态 <b>{{fresh?'any':'below'}}</b></div>
    <div class="choice" v-else>{{k===0?'local':'shared'}} 的上限 <b>{{fresh?100:99}}</b></div>
    <div class="cells" style="--n:4"><span v-for="(name,n) in names" :key="name" :class="{edge:changed(n),on:group(n)===k&&!changed(n)}">{{name}}<small>{{changed(n)?'保留':'可证'}}</small></span></div>
    <small>着色的是本次重查的调用分量。虚线表示失去证明。</small>
    <div class="result" aria-live="polite"><b>重查 {{[1,9,2][k]}} 处，改变 {{fresh?[1,8,2][k]:0}} 处。</b>
     {{fresh?desc[k]:'旧程序的十二处比较都可以消去。'}}</div>
  </section>
</template>

<style scoped>
@import './study.css';

</style>
