"""
console.py - Console output for pipeline results.

Produces a human-readable summary using Rich formatting.
"""

import logging
from typing import Optional

from schemas import ModelCategory, PipelineOutput, RankedModel

logger = logging.getLogger(__name__)

# Try to import rich for pretty output, fall back to plain text
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    logger.warning("Rich not installed, using plain text output")


class ConsoleOutputWriter:
    """
    Writes pipeline output to console.
    
    Uses Rich for pretty formatting if available,
    falls back to plain text otherwise.
    """
    
    def __init__(
        self,
        max_models_display: int = 25,
        show_ignored: bool = False,
    ):
        self.max_models_display = max_models_display
        self.show_ignored = show_ignored
        
        if RICH_AVAILABLE:
            self.console = Console()
        else:
            self.console = None
    
    def write(self, output: PipelineOutput) -> None:
        """Write pipeline output to console."""
        if RICH_AVAILABLE:
            self._write_rich(output)
        else:
            self._write_plain(output)
    
    def _write_rich(self, output: PipelineOutput) -> None:
        """Write output using Rich formatting."""
        # Header
        self.console.print()
        self.console.print(
            Panel.fit(
                "[bold blue]Model Radar Report[/bold blue]",
                subtitle=f"Generated: {output.stats.run_date.strftime('%Y-%m-%d %H:%M UTC')}",
            )
        )
        self.console.print()
        
        # Stats summary
        self._print_stats_rich(output)
        
        # Benchmark models
        if output.benchmark_models:
            self._print_category_rich(
                "BENCHMARK",
                output.benchmark_models,
                "green",
                "High priority models for benchmarking",
            )
        
        # Watch models
        if output.watch_models:
            self._print_category_rich(
                "WATCH",
                output.watch_models[:self.max_models_display],
                "yellow",
                "Models worth monitoring",
            )
        
        # Ignored models (optional)
        if self.show_ignored and output.ignore_models:
            self._print_category_rich(
                "IGNORE",
                output.ignore_models[:10],
                "dim",
                "Low priority models",
            )
        
        self.console.print()
    
    def _print_stats_rich(self, output: PipelineOutput) -> None:
        """Print statistics using Rich."""
        stats = output.stats
        
        table = Table(title="Pipeline Statistics", show_header=False)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="white")
        
        table.add_row("Models Fetched", str(stats.models_fetched))
        table.add_row("After Hard Filter", str(stats.models_after_hard_filter))
        table.add_row("Enriched (LLM)", str(stats.models_enriched))
        table.add_row("─" * 20, "─" * 10)
        table.add_row("[green]Benchmark[/green]", f"[green]{stats.models_benchmark}[/green]")
        table.add_row("[yellow]Watch[/yellow]", f"[yellow]{stats.models_watch}[/yellow]")
        table.add_row("[dim]Ignore[/dim]", f"[dim]{stats.models_ignore}[/dim]")
        
        if stats.errors:
            table.add_row("─" * 20, "─" * 10)
            table.add_row("[red]Errors[/red]", f"[red]{len(stats.errors)}[/red]")
        
        self.console.print(table)
        self.console.print()
    
    def _print_category_rich(
        self,
        category: str,
        models: list[RankedModel],
        color: str,
        description: str,
    ) -> None:
        """Print a category of models using Rich."""
        self.console.print(
            f"[bold {color}]━━━ {category} ({len(models)} models) ━━━[/bold {color}]"
        )
        self.console.print(f"[dim]{description}[/dim]")
        self.console.print()
        
        table = Table(show_header=True, header_style=f"bold {color}")
        table.add_column("#", style="dim", width=3)
        table.add_column("Model", style="white", max_width=40)
        table.add_column("Params", justify="right", width=8)
        table.add_column("Score", justify="right", width=6)
        table.add_column("Priority", justify="center", width=8)
        table.add_column("Hardware", width=20)
        
        for i, model in enumerate(models[:self.max_models_display], 1):
            # Format parameters
            params = self._format_params(model.parameter_count_b)
            
            # Format score
            score = f"{model.final_score:.2f}"
            
            # Format priority
            priority = model.benchmark_priority.value if model.benchmark_priority else "-"
            priority_style = {
                "high": "[green]HIGH[/green]",
                "medium": "[yellow]MED[/yellow]",
                "low": "[dim]low[/dim]",
            }.get(priority, priority)
            
            # Format hardware
            hardware = ", ".join(model.hardware_fit[:2]) if model.hardware_fit else "-"
            
            table.add_row(
                str(i),
                model.model_id,
                params,
                score,
                priority_style,
                hardware,
            )
        
        self.console.print(table)
        
        # Show summaries for top models
        if category == "BENCHMARK":
            self._print_summaries_rich(models[:5])
        
        self.console.print()
    
    def _print_summaries_rich(self, models: list[RankedModel]) -> None:
        """Print summaries for top models."""
        self.console.print()
        self.console.print("[bold]Top Model Summaries:[/bold]")
        
        for model in models:
            if model.summary:
                self.console.print()
                self.console.print(f"[cyan]{model.model_id}[/cyan]")
                self.console.print(f"  {model.summary[:200]}...")
                if model.use_cases:
                    self.console.print(f"  [dim]Use cases: {', '.join(model.use_cases[:3])}[/dim]")
    
    def _write_plain(self, output: PipelineOutput) -> None:
        """Write output using plain text formatting."""
        stats = output.stats
        
        print("\n" + "=" * 60)
        print("MODEL RADAR REPORT")
        print(f"Generated: {stats.run_date.strftime('%Y-%m-%d %H:%M UTC')}")
        print("=" * 60)
        
        # Stats
        print("\nPIPELINE STATISTICS")
        print("-" * 40)
        print(f"  Models Fetched:     {stats.models_fetched}")
        print(f"  After Hard Filter:  {stats.models_after_hard_filter}")
        print(f"  Enriched (LLM):     {stats.models_enriched}")
        print(f"  Benchmark:          {stats.models_benchmark}")
        print(f"  Watch:              {stats.models_watch}")
        print(f"  Ignore:             {stats.models_ignore}")
        
        if stats.errors:
            print(f"  Errors:             {len(stats.errors)}")
        
        # Benchmark models
        if output.benchmark_models:
            print("\n" + "=" * 60)
            print(f"BENCHMARK ({len(output.benchmark_models)} models)")
            print("-" * 60)
            self._print_models_plain(output.benchmark_models)
        
        # Watch models
        if output.watch_models:
            print("\n" + "=" * 60)
            print(f"WATCH ({len(output.watch_models)} models)")
            print("-" * 60)
            self._print_models_plain(output.watch_models[:self.max_models_display])
        
        print("\n")
    
    def _print_models_plain(self, models: list[RankedModel]) -> None:
        """Print models in plain text format."""
        for i, model in enumerate(models, 1):
            params = self._format_params(model.parameter_count_b)
            priority = model.benchmark_priority.value if model.benchmark_priority else "-"
            
            print(f"\n  {i}. {model.model_id}")
            print(f"     Params: {params} | Score: {model.final_score:.2f} | Priority: {priority}")
            
            if model.summary:
                summary = model.summary[:100] + "..." if len(model.summary) > 100 else model.summary
                print(f"     {summary}")
    
    def _format_params(self, params_b: Optional[float]) -> str:
        """Format parameter count for display."""
        if params_b is None:
            return "?"
        if params_b >= 1:
            return f"{params_b:.1f}B"
        return f"{params_b * 1000:.0f}M"


def create_writer(config: dict) -> ConsoleOutputWriter:
    """Factory function to create a ConsoleOutputWriter from config."""
    console_config = config.get("output", {}).get("console", {})
    return ConsoleOutputWriter(
        max_models_display=console_config.get("max_models_display", 25),
        show_ignored=console_config.get("show_ignored", False),
    )
