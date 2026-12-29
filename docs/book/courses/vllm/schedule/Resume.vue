<script setup>
import { computed, ref } from 'vue'
import './schedule.css'
const i=ref(0)
const steps=[
 ['第 4 轮查找',8,'P 仍在运行','八张命中页全部在空闲队列。缺少第九张页，查找没有变成模型输入。'],
 ['第 4 轮结束',17,'P 归还九页','P 已把页 13 归还到队首。调度器要等下一次安排才能使用这份容量。'],
 ['第 5 轮分配',8,'Q 取得九页','重新命中八页，另从队首取 13，剩下八张空闲页。Q 的第一次恢复输入在位置 128。']]
const queue=computed(()=>[[17,16,15,14,12,11,10,9],[13,17,16,15,14,12,11,10,9,8,7,6,5,4,3,2,1],[8,7,6,5,4,3,2,1]][i.value])
</script>
<template>
  <figure class="ve" aria-label="两次查找之间空闲队列的变化">
    <div class="controls">
      <button v-for="(r,j) in steps" :key="j" type="button" :aria-pressed="i===j" @click="i=j">{{r[0]}}</button>
    </div>
    <div class="subtitle"><b>队首在左上方</b><span>{{steps[i][2]}}</span></div>
    <div class="tiles">
      <span v-for="n in queue" :key="n" :class="{used:n>=9&&n!==13,evicted:n===13}">{{n}}</span>
    </div>
    <div class="box" aria-live="polite"><b>空闲 {{steps[i][1]}} 页</b> · {{i===2?'Q 现有引用':'Q 尚无引用'}}<br>{{steps[i][3]}}</div>
    <figcaption>{{['绿色的八页都曾由 Q 持有。P 的第九页 13 此时不在队列里。','橙色的 13 是 P 未写满的最后一页，绿色是 Q 刚刚交还的八页。','Q 取回八张旧页，再取页 13 保存新的输入。余下八页来自 P。'][i]}}</figcaption>
  </figure>
</template>
