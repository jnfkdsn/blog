<script setup>
import { ref, computed } from 'vue'
const stage=ref(2)
const names=['取得加法','创建常量','插到加法前','改接右输入','折叠清理']
const owner=computed(()=>['未创建','调用者','所在块','所在块','已清理'][stage.value])
</script>

<template>
  <section class="bench device-plot" aria-label="把加法的第二个输入从 7 换成 8">
    <strong>把加法的第二个输入从 7 换成 8</strong>
    <div class="bar"><button v-for="(name,i) in names" :key="i" :aria-pressed="stage===i" @click="stage=i">{{name}}</button></div>
    <small>块里按顺序排列的操作</small>
    <div class="chain" v-if="stage!==4"><span>17</span><span :class="{faint:stage===3}">7</span><span v-if="stage>=2" :class="stage===3?'active':'faint'">8</span><span>addi</span><span>return</span></div>
    <div v-else class="chain"><span>25</span><span>return</span></div>
    <small>划线表示当前无人使用</small>
    <div class="stack" aria-live="polite">
     <div class="band"><span>常量 8 的管理者</span><b>{{owner}}</b></div>
     <div class="band"><span>加法的使用关系</span><b>{{stage===4?'已折叠':stage===3?'17 + 8':'17 + 7'}}</b></div>
     <div class="band" :class="{on:stage>=3}"><span>返回值</span><b>{{stage>=3?25:24}}</b></div>
    </div>
  </section>
</template>

<style scoped>
@import './tools.css';
</style>
