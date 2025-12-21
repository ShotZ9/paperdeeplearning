#!/usr/bin/env python3
"""
view_logs.py
Utility to view and analyze log.txt from BYOL experiments

Usage:
    # View entire log
    python view_logs.py --log log.txt
    
    # View only errors
    python view_logs.py --log log.txt --level ERROR
    
    # View recent entries (last 50 lines)
    python view_logs.py --log log.txt --tail 50
    
    # Search for specific text
    python view_logs.py --log log.txt --search "accuracy"
    
    # Generate summary report
    python view_logs.py --log log.txt --summary
"""

import argparse
import re
from datetime import datetime
from collections import defaultdict


class LogAnalyzer:
    """Analyze BYOL experiment logs"""
    
    def __init__(self, log_file='log.txt'):
        self.log_file = log_file
        self.entries = []
        self._parse_log()
    
    def _parse_log(self):
        """Parse log file into structured entries"""
        try:
            with open(self.log_file, 'r') as f:
                for line in f:
                    # Parse log format: [timestamp] [level] message
                    match = re.match(r'\[([^\]]+)\] \[([^\]]+)\] (.+)', line)
                    if match:
                        timestamp_str, level, message = match.groups()
                        try:
                            timestamp = datetime.strptime(timestamp_str, '%Y-%m-%d %H:%M:%S')
                        except ValueError:
                            timestamp = None
                        
                        self.entries.append({
                            'timestamp': timestamp,
                            'level': level,
                            'message': message.strip(),
                            'raw': line.strip()
                        })
                    else:
                        # Non-standard log line
                        self.entries.append({
                            'timestamp': None,
                            'level': 'RAW',
                            'message': line.strip(),
                            'raw': line.strip()
                        })
        except FileNotFoundError:
            print(f"Error: Log file not found: {self.log_file}")
            self.entries = []
    
    def filter_by_level(self, level):
        """Filter entries by log level"""
        return [e for e in self.entries if e['level'] == level]
    
    def search(self, query, case_sensitive=False):
        """Search for text in log messages"""
        if case_sensitive:
            return [e for e in self.entries if query in e['message']]
        else:
            query_lower = query.lower()
            return [e for e in self.entries if query_lower in e['message'].lower()]
    
    def get_tail(self, n=50):
        """Get last n entries"""
        return self.entries[-n:]
    
    def print_entries(self, entries, show_timestamp=True, show_level=True):
        """Pretty print log entries"""
        for entry in entries:
            parts = []
            
            if show_timestamp and entry['timestamp']:
                parts.append(f"[{entry['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}]")
            
            if show_level and entry['level'] != 'RAW':
                # Color code by level
                level = entry['level']
                if level == 'ERROR':
                    level_str = f"\033[91m[{level}]\033[0m"  # Red
                elif level == 'WARNING':
                    level_str = f"\033[93m[{level}]\033[0m"  # Yellow
                elif level == 'SUCCESS':
                    level_str = f"\033[92m[{level}]\033[0m"  # Green
                elif level == 'RESULT':
                    level_str = f"\033[96m[{level}]\033[0m"  # Cyan
                else:
                    level_str = f"[{level}]"
                parts.append(level_str)
            
            parts.append(entry['message'])
            print(' '.join(parts))
    
    def generate_summary(self):
        """Generate summary statistics from logs"""
        print("\n" + "="*80)
        print("LOG SUMMARY")
        print("="*80)
        
        if not self.entries:
            print("No log entries found.")
            return
        
        # Count by level
        level_counts = defaultdict(int)
        for entry in self.entries:
            level_counts[entry['level']] += 1
        
        print(f"\nTotal entries: {len(self.entries)}")
        print(f"\nEntries by level:")
        for level in ['INFO', 'SUCCESS', 'RESULT', 'WARNING', 'ERROR', 'RAW']:
            if level in level_counts:
                print(f"  {level:10s}: {level_counts[level]:5d}")
        
        # Time range
        timestamps = [e['timestamp'] for e in self.entries if e['timestamp']]
        if timestamps:
            print(f"\nTime range:")
            print(f"  First entry: {min(timestamps).strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"  Last entry:  {max(timestamps).strftime('%Y-%m-%d %H:%M:%S')}")
            duration = (max(timestamps) - min(timestamps)).total_seconds()
            print(f"  Duration:    {duration/3600:.1f} hours")
        
        # Extract experiment results
        results = self.filter_by_level('RESULT')
        if results:
            print(f"\n{len(results)} experiment results found:")
            for entry in results:
                print(f"  • {entry['message']}")
        
        # Show errors
        errors = self.filter_by_level('ERROR')
        if errors:
            print(f"\n{len(errors)} errors found:")
            for entry in errors[:5]:  # Show first 5
                print(f"  • {entry['message']}")
            if len(errors) > 5:
                print(f"  ... and {len(errors) - 5} more errors")
        
        # Show warnings
        warnings = self.filter_by_level('WARNING')
        if warnings:
            print(f"\n{len(warnings)} warnings found:")
            for entry in warnings[:5]:
                print(f"  • {entry['message']}")
            if len(warnings) > 5:
                print(f"  ... and {len(warnings) - 5} more warnings")
        
        print("="*80)
    
    def extract_accuracies(self):
        """Extract all accuracy values from logs"""
        accuracies = []
        
        pattern = r'(\d+\.?\d*)%\s+accuracy'
        
        for entry in self.entries:
            matches = re.findall(pattern, entry['message'])
            for match in matches:
                try:
                    acc = float(match)
                    accuracies.append({
                        'timestamp': entry['timestamp'],
                        'accuracy': acc,
                        'message': entry['message']
                    })
                except ValueError:
                    pass
        
        return accuracies
    
    def show_accuracy_progress(self):
        """Show accuracy progression over time"""
        accuracies = self.extract_accuracies()
        
        if not accuracies:
            print("No accuracy values found in logs.")
            return
        
        print("\n" + "="*80)
        print("ACCURACY PROGRESS")
        print("="*80)
        
        for i, acc_info in enumerate(accuracies, 1):
            timestamp_str = acc_info['timestamp'].strftime('%Y-%m-%d %H:%M:%S') if acc_info['timestamp'] else 'N/A'
            print(f"{i:3d}. [{timestamp_str}] {acc_info['accuracy']:6.2f}% - {acc_info['message'][:60]}")
        
        if accuracies:
            best = max(accuracies, key=lambda x: x['accuracy'])
            print(f"\nBest accuracy: {best['accuracy']:.2f}%")
            print(f"Message: {best['message']}")
        
        print("="*80)


def parse_args():
    p = argparse.ArgumentParser(description='View and analyze BYOL experiment logs')
    
    p.add_argument('--log', type=str, default='log.txt',
                   help='Path to log file')
    p.add_argument('--level', type=str, 
                   choices=['INFO', 'SUCCESS', 'RESULT', 'WARNING', 'ERROR', 'RAW'],
                   help='Filter by log level')
    p.add_argument('--tail', type=int,
                   help='Show last N entries')
    p.add_argument('--search', type=str,
                   help='Search for text in logs')
    p.add_argument('--summary', action='store_true',
                   help='Show summary statistics')
    p.add_argument('--accuracies', action='store_true',
                   help='Show accuracy progression')
    p.add_argument('--no-timestamp', action='store_true',
                   help='Hide timestamps')
    p.add_argument('--no-level', action='store_true',
                   help='Hide log levels')
    
    return p.parse_args()


def main():
    args = parse_args()
    
    analyzer = LogAnalyzer(args.log)
    
    if not analyzer.entries:
        print(f"No entries found in {args.log}")
        return
    
    # Show summary
    if args.summary:
        analyzer.generate_summary()
        return
    
    # Show accuracy progression
    if args.accuracies:
        analyzer.show_accuracy_progress()
        return
    
    # Filter and display
    entries = analyzer.entries
    
    if args.level:
        entries = analyzer.filter_by_level(args.level)
        print(f"\nFiltered by level: {args.level}")
        print(f"Found {len(entries)} entries\n")
    
    if args.search:
        entries = analyzer.search(args.search)
        print(f"\nSearch results for: '{args.search}'")
        print(f"Found {len(entries)} entries\n")
    
    if args.tail:
        entries = entries[-args.tail:] if len(entries) > args.tail else entries
        print(f"\nShowing last {len(entries)} entries\n")
    
    # Print filtered entries
    if entries:
        analyzer.print_entries(
            entries,
            show_timestamp=not args.no_timestamp,
            show_level=not args.no_level
        )
    else:
        print("No entries match the filter criteria.")


if __name__ == '__main__':
    main()