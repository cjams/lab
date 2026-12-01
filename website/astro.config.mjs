import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import react from '@astrojs/react';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { labStudioIntegration } from './src/studio/dev-integration.mjs';

export default defineConfig({
  site: 'https://lab.connorjdavis.com',
  integrations: [mdx(), react(), labStudioIntegration()],
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
    shikiConfig: { themes: { light: 'github-light', dark: 'github-dark' } },
  },
});
