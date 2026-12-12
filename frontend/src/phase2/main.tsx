import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import '../shared/theme.css'
import '../dashboard/dashboard.css'
import './phase2.css'
import Phase2 from './Phase2'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Phase2 />
  </StrictMode>,
)
