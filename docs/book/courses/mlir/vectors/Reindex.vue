<script setup>
import { ref } from 'vue'
const pick=ref(3)
const orders=[[0,1,2,3,4,5],[0,3,1,4,2,5]]

</script>

<template>
  <section class="bench" aria-label="追踪改形状与转置中的同一项">
    <strong>在原向量中选一项</strong>
    <div class="matrix" style="--n:3">
      <button v-for="i in orders[0]" :key="i" :aria-pressed="pick===i" @click="pick=i">{{i}}</button>
    </div>
    <div class="arrays">
      <div v-for="(order,k) in orders" :key="k">
        <b>{{k?'transpose':'shape_cast'}}</b>
        <div class="matrix" style="--n:2">
          <span v-for="v in order" :key="v" :class="{hit:v===pick}">{{v}}</span>
        </div>
        新坐标 ({{Math.floor(order.indexOf(pick)/2)}}, {{order.indexOf(pick)%2}})
      </div>
    </div>
    <div class="result" aria-live="polite">原坐标 ({{Math.floor(pick/3)}}, {{pick%3}})。{{orders[1][pick]===pick?'这项恰好落在同一位置。试试另一项。':'左边按编号排，右边沿原列排。'}}</div>
  </section>
</template>

<style scoped>
@import './axes.css';
</style>
