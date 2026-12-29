<script setup>
import { computed, ref } from 'vue'
import './schedule.css'
const at=ref(1)
const states=[
 ['X 独占',1,0,[1,1,1,0],14,'4、5、…、17','X 只用到了页 3 的第一个位置，这页尚未建立索引。'],
 ['Y 加入',1,1,[2,2,1,1],13,'5、6、…、17','页 1 和 2 的引用数增加。Y 只从空闲队列新取了页 4。'],
 ['Y 结束',1,0,[1,1,1,0],14,'4、5、…、17','页 4 被归还。X 还持有页 1 和 2。'],
 ['X 结束',0,0,[0,0,0,0],17,'3、4、…、17、2、1','页 2、1 在队尾等待复用或驱逐。页 3 无键，先被取用。'],
 ['Z 加入',1,0,[1,1,1,0],14,'4、5、…、17','Z 命中的两页原本都空闲，连同新取的页 3，共占用三页空闲空间。']]
const now=computed(()=>states[at.value])
</script>
<template>
  <figure class="ve" aria-label="请求块表、前四页的引用数和空闲队列">
    <div class="controls">
      <button v-for="(s,i) in states" :key="i" type="button" :aria-pressed="at===i" @click="at=i">{{s[0]}}</button>
    </div>
    <div aria-live="polite">
      <div class="pair">
        <div class="box">{{at===4?'Z':'X'}}　{{now[1]?'[1, 2, 3]':'无引用'}}</div>
        <div class="box">Y　{{now[2]?'[1, 2, 4]':'无引用'}}</div>
      </div>
      <div class="tiles space" style="grid-template-columns:repeat(4,1fr)">
        <span v-for="(r,i) in now[3]" :key="i" :class="{used:r>0}">
          <b>页 {{i+1}}</b><span>引用 {{r}}</span><small>{{i<2?'有键':'无键'}}</small>
        </span>
      </div>
      <div class="subtitle"><b>空闲 {{now[4]}} 页</b><span class="mono">{{now[5]}}</span></div>
    </div>
    <figcaption>队首先取，左侧为队首。{{now[6]}}</figcaption>
  </figure>
</template>
