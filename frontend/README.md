# ResearchGraph frontend

The frontend uses Next.js (App Router), React, and TypeScript.

## Create the application

From the repository root:

```bash
cd frontend
npx create-next-app@latest . --typescript --eslint --app --src-dir --use-npm
npm run dev
```

Open http://localhost:3000.

## Conventions

- Keep API calls in a typed client/service layer.
- Read the backend URL from an environment variable such as `NEXT_PUBLIC_API_URL`.
- Validate API response shapes at the boundary.
- Do not put secrets in `NEXT_PUBLIC_*` variables; those are exposed to the browser.
- Keep UI components separate from data-fetching and domain logic.

The frontend is a planned component; the application scaffold has not yet been generated.
