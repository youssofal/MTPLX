import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { getJson, postJson } from "../lib/api";

export type Status = {
  state: string; model: string; busy: boolean; pending?: boolean;
  engine_port: number; failed: boolean;
  forge: null | { exit: number | null; steps: { stage: string; progress: number }[] };
  pull?: null | {
    exit: number | null; repo: string | null;
    progress?: { size_bytes?: number; total_bytes?: number; rate_bps?: number };
  };
};
const root = "/admin/web/";

export function displayModel(reference?: string | null) {
  return reference?.split("/").pop()?.replace(/^.*?--/, "").replaceAll("-", " ");
}

export function usePanel() {
  const cache = useQueryClient();
  const status = useQuery({
    queryKey: ["panel"], retry: false,
    queryFn: () => getJson<Status>(root + "status"),
    refetchInterval: query => query.state.error?.message.startsWith("404") ? false : 2000,
  });
  const command = useMutation({
    mutationFn: ({ action, model, repo }: { action: string; model?: string; repo?: string }) =>
      postJson<{ message?: string; verdict?: string }>(root + action, { model, repo }),
    onSettled: () => {
      void cache.invalidateQueries({ queryKey: ["panel"] });
      void cache.invalidateQueries({ queryKey: ["models"] });
    },
  });
  return { status: status.data, checking: status.isPending, command };
}
