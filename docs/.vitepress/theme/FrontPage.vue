<script setup lang="ts">
import { useData, withBase } from 'vitepress'
import BookIcon from './BookIcon.vue'
import SystemPlate from './SystemPlate.vue'
import CourseCover from './CourseCover.vue'
import ResumeLink from './ResumeLink.vue'

const { frontmatter } = useData()
const topics = [
  ['code','C++ 工程基础','cpp'],
  ['layers','编译系统','compile'],
  ['chip','硬件架构','hardware'],
  ['tiles','算子编程与优化','kernels'],
  ['network','模型与推理系统','inference'],
  ['book','论文精读','papers'],
] as const
</script>

<template>
  <main class="library-page">
    <div class="opening">
      <div class="book-width opening-inner">
        <div class="opening-copy">
          <p class="kicker">AI COMPILER <span>/</span> AI INFRA</p>
          <h1>从程序到系统</h1>
          <p class="opening-description">从一个函数的编译，到一次大模型请求的执行。<br class="wide-break">借助源码、推导和实验，读懂 AI 系统如何运转。</p>
          <div class="opening-links">
            <a class="book-button primary" :href="withBase('/book/courses/')">浏览课程<BookIcon name="arrow" /></a>
            <a class="book-button" :href="withBase('/book/')"><BookIcon name="compass" />学习路线</a>
          </div>
        </div>
        <div class="opening-illustration"><SystemPlate /></div>
      </div>
    </div>
    <div class="book-width">
      <ResumeLink />
      <a class="lab-shortcut" :href="withBase('/book/labs/')">
        <BookIcon name="code" /><strong>实验中心</strong>
        <span>下载课程实验包，动手复现书中的程序与编译结果</span>
        <BookIcon name="arrow" />
      </a>
      <section class="shelf-block">
        <div class="shelf-title">
          <h2>精选课程</h2>
          <a class="more-link" :href="withBase('/book/courses/')">全部课程<BookIcon name="arrow" /></a>
        </div>
        <div class="featured-grid">
          <a v-for="course in frontmatter.cards" :key="course.slug" class="featured-course"
             :href="withBase(course.link)">
            <CourseCover :slug="course.slug" />
            <div class="cover-info">
              <h3>{{ course.text }}</h3>
              <p>{{ course.description }}</p>
              <div class="cover-details">
                <BookIcon name="book" />
                <span>{{ course.scope }}</span>
                <span class="dot">·</span><span>{{ course.articles }} 篇</span>
                <BookIcon name="arrow" />
              </div>
            </div>
          </a>
        </div>
      </section>
      <section class="shelf-block topics">
        <div class="shelf-title">
          <h2>专题查阅</h2>
          <a class="more-link" :href="withBase('/notes/')">专题知识库<BookIcon name="arrow" /></a>
        </div>
        <div class="topic-links">
          <a v-for="[icon,title,slug] in topics" :key="slug" :href="withBase('/notes/'+slug+'/')">
            <BookIcon :name="icon" />{{ title }}<BookIcon name="diagonal" />
          </a>
        </div>
      </section>
    </div>
  </main>
</template>

<style>
.opening {
  background: linear-gradient(110deg, var(--paper) 24%, var(--hero-wash));
  border-bottom: 1px solid var(--vp-c-divider);
}
.opening-inner {
  display: grid;
  grid-template-columns: 49% 51%;
  align-items: center;
}
.opening-copy { position: relative; z-index: 1; padding-block: 48px; }
.opening-copy h1 {
  font-size: clamp(48px, 4.9vw, 70px);
  letter-spacing: .018em;
  margin: 22px 0 20px;
  line-height: 1.18;
  font-weight: 800;
  -webkit-text-stroke: .018em;
}
.opening-description { color: var(--vp-c-text-2); font-size: clamp(16px, 1.35vw, 19px); line-height: 1.95; text-wrap: balance; }
.opening-links { display: flex; gap: 14px; margin-top: 30px; }
.opening-illustration { padding-block: 12px; position: relative; }
.opening-illustration::before {
  content: '';
  position: absolute;
  inset: 0 -4% 0 -10%;
  background: radial-gradient(var(--dot-ink) .85px, transparent 1px) center / 15px 15px;
  mask-image: radial-gradient(ellipse, #000 12%, transparent 74%);
}
.system-plate {
  position: relative;
  display: block;
  width: 100%;
  height: auto;
  max-height: 428px;
  color: #518e88;
  --plate-text: #35605e;
}
.dark .system-plate { color: #82c6b5; --plate-text: #b0d9cf; }
.lab-shortcut {
  display: grid;
  grid-template-columns: auto auto 1fr auto;
  align-items: center;
  gap: 14px;
  margin-top: 24px;
  padding: 16px 22px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 12px;
  color: var(--vp-c-brand-1);
  background: var(--vp-c-bg-alt);
}
.lab-shortcut:hover { border-color: var(--edge-hover); }
.lab-shortcut span { color: var(--vp-c-text-2); font-size: 15px; }
@media (max-width: 639px) {
  .lab-shortcut { grid-template-columns: auto 1fr auto; gap: 4px 10px; padding: 14px 16px; }
  .lab-shortcut span { grid-area: 2 / 1 / 3 / -1; font-size: 14px; }
}
.shelf-block { padding-top: 38px; }
.shelf-title, .cover-details { display:flex; align-items:center; }
.shelf-title { justify-content:space-between; margin-bottom: 20px; }
.featured-grid, .topic-links { display:grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 22px; }
.featured-course {
  border: 1px solid var(--vp-c-divider);
  border-radius: 14px;
  overflow: hidden;
  background-color: var(--vp-c-bg);
  display: flex;
  flex-direction: column;
  box-shadow: 0 3px 8px #10392d04;
  transition: border-color .18s, box-shadow .18s;
}
.featured-course:hover { border-color: var(--edge-hover); box-shadow: 0 5px 18px #1843360d; }
.featured-course:hover h3, .featured-course:hover .cover-details svg:last-child { color: var(--vp-c-brand-1); }
.featured-course .course-cover { height: clamp(104px, 9.3vw, 132px); }
.cover-info { flex: 1; padding: 19px 23px 17px; display:flex; flex-direction:column; }
.cover-info h3 { font-weight: 700; line-height:1.5; font-size: clamp(18px, 1.53vw, 21px); }
.cover-info p { font-size:15px; line-height:1.75; margin: 7px 0 18px; color: var(--vp-c-text-2); }
.cover-details { font-size:14px; color: var(--muted-ink); gap: 8px; margin-top: auto; }
.cover-details svg:first-child { width:16px; }
.cover-details svg:last-child { margin-left:auto; }
.topics { padding-top: 44px; }
.topic-links { gap: 0 26px; }
.topic-links a { display:flex; align-items:center; gap:12px; font-size: 16px; font-weight: 550; padding:18px 4px; border-top: 1px solid var(--vp-c-divider); }
.topic-links a:hover, .topic-links a svg { color: var(--vp-c-brand-1); }
.topic-links a svg:last-child { margin-left:auto; width: 16px; }
@media (max-width: 959px) {
  .opening-copy h1 { font-size: clamp(38px, 5.4vw, 52px); }
  .wide-break { display:none; }
  .featured-grid, .topic-links { column-gap: 14px; }
  .cover-info { padding: 16px; }
  .featured-course .course-cover { height: 96px; }
  .cover-info p { font-size: 14px; }
}
@media (max-width: 759px) {
  .opening-inner { display:flex; flex-direction:column; }
  .opening-copy { padding: 38px 0 8px; width: 100%; max-width: 500px; }
  .opening-copy h1 { margin: 16px 0 14px; font-size: clamp(38px, 10.9vw, 54px); }
  .opening-description { line-height: 1.8; }
  .opening-links { margin-top: 21px; gap: 10px; }
  .opening-illustration { width: min(100%, 389px); padding: 11px 0 14px; }
  .opening-illustration::before { inset:0 -3%; }
  .system-plate { max-height: 256px; }
  .system-plate text { font-size: 17px; letter-spacing: 0; }
  .featured-grid { grid-template-columns: 1fr; gap: 18px; }
  .featured-course .course-cover { height: 108px; }
  .cover-info { padding: 17px 19px; }
  .cover-info h3 { font-size: 20px; }
  .cover-info p { font-size: 15px; margin: 6px 0 12px; }
  .shelf-block { padding-top: 28px; }
  .shelf-title { margin-bottom: 16px; }
  .topic-links { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .topic-links a { font-size: 14px; gap: 6px; }
  .topic-links a svg:last-child { display: none; }
  .topic-links a svg { width: 17px; }
}
@media (max-width: 374px) {
  .topic-links { grid-template-columns: 1fr; }
  .opening-copy .book-button { padding-inline: 15px; }
}
</style>
